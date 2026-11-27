"""GLUT lookup-table drafter build with target-feature injection (used by joint/convert.py).

Same method as ../drafter.py: product-quantized projections, ridge-refit tables,
sequential exact/converted calibration, residual-drift correction, balanced MLP channel
grouping and scaling, midrange-centered int8 tables, held-out output temperature. The
difference is INJ: when set, the target-feature injection is added to the residual stream
in both calibration streams, so the tables are fit to the model that runs with it.
"""
import gc
import math
import time
import torch
import torch.nn.functional as F

L, K, NSEQ, BS = 4, 16, 60, 4   # L4 K16 int8 fits the 0.1406 budget; HOLD of the NSEQ are held out
HOLD = 4   # calibration sequences held out of all fitting, used only to pick the output temperature
T_GRID = (0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.35, 1.5)   # finer near 1
TARGET_TEMP = True   # pick t against the target's (1.7B) probabilities on the held-out sequences
TGT_GUARD_S = 1450   # skip loading the target if the build has already used this many seconds
KM_N = 4096   # k-means subsample size
GRAM_NB = 8   # column blocks for the symmetric Gram (computes 9/16 of the dense product)
BITS = {}   # per-projection table bits (default int8)
BETA = {"q_proj": 3.0, "k_proj": 3.0, "v_proj": 3.0, "o_proj": 10.0,
        "gate_proj": 3.0, "up_proj": 3.0, "down_proj": 10.0}
CHUNK = 1024
ALIAS = {"k_proj": "q_proj", "v_proj": "q_proj", "up_proj": "gate_proj"}  # share inputs
LOG_LAYERS = set()   # L14 log (~30 s) dropped to pay for the down grouping score
RESID = {"o_proj": 1.0, "down_proj": 1.0}   # fraction of residual-stream drift the tables try to cancel
KAPPA = 16.0   # pseudo-count pulling the exact-input cell means toward P (only matters for rare cells)
DRIFT_CLIP = 4.0   # per-token drift-target norm clipped at this multiple of the median norm
PAIR_DOWN = True   # choose down_proj's channel pairing (via a free permutation of the MLP intermediate dim)
PAIR_SCORE = False   # a=1 fixed (no per-layer scoring of the scale exponent)
SCORE_N = 1024   # tokens for the grouping score (768 codebooks x 16 centroids; ~1-2 s/layer)
SCALE_EXPS = (0.0, 0.5, 1.0)   # candidate exponents a for the free down-input scaling s_j = ||W_down[:, j]||^a
INJ = None   # target-feature injection provider (set by joint/convert.py): INJ.add(layer, hs) -> hs + v
KM_LOG = []   # per-group k-means init stats, printed once per layer


def balanced_groups(imp, Lg):
    """OPQ eigenvalue allocation for groups of Lg channels. Channels are dealt in rounds of C (descending
    importance), and in each round the largest remaining channel goes to the group with the smallest current
    log-importance product, so every group ends with a similar product (the AM-GM lower bound on the sum of
    per-group distortions). For Lg=2 this is balanced pairing (i-th largest with i-th smallest)."""
    d = imp.numel()
    C = d // Lg
    order = imp.argsort(descending=True)
    li = imp.clamp(min=imp.max().item() * 1e-12).log()
    load = torch.zeros(C)
    groups = torch.empty(C, Lg, dtype=torch.long)
    for r in range(Lg):
        dims = order[r * C:(r + 1) * C]
        b = load.argsort()
        groups[b, r] = dims
        load[b] += li[dims]
    return groups.reshape(-1)


def choose_perm(X, W, n=KM_N, n_score=SCORE_N):
    """Channel grouping + encoder scaling for an L-dim PQ of input X [N, d] feeding W [m, d].
    Returns (perm or None, scale [d] in permuted order or None, stats).
    the permutation is always log-balanced (balanced_groups).
    Candidates are channel scalings s_j = ||W[:, j]||^a (a in SCALE_EXPS, geometric mean 1), which reweight the
    Euclidean k-means/encoder metric toward the output-weighted one. Score = output-weighted distortion
    sum_j ||W[:, j]||^2 (x_j - p_j)^2 of k-means run in the scaled space, on an n_score-token subsample."""
    N, d = X.shape
    if d % L:
        return None, None, "pair n/a"
    sub = X[torch.randperm(N, generator=torch.Generator().manual_seed(2))[:n]]
    wc = W.pow(2).sum(0)                       # ||W[:, j]||^2
    imp = sub.pow(2).mean(0) * wc
    p = balanced_groups(imp, L)
    lw = wc[p].clamp(min=wc.max().item() * 1e-8).log()
    lw = lw - lw.mean()
    cands = {a: (0.5 * a * lw).exp().clamp(1e-3, 1e3) for a in SCALE_EXPS}   # s = ||W col||^a, geo-mean 1
    if not PAIR_SCORE:
        a = SCALE_EXPS[-1]
        return p, (None if a == 0 else cands[a]), f"pair balanced scale a={a} (fixed)"
    sub = sub[:n_score, p]
    ns = sub.shape[0]
    wg = wc[p].view(d // L, 1, L)

    def dist(s):
        Xs = (sub * s).reshape(ns, d // L, L).transpose(0, 1).contiguous()
        P, _ = kmeans(Xs, K)
        a = ((P * P).sum(-1)[:, None, :] - 2 * Xs @ P.transpose(1, 2)).argmin(-1)
        R = (Xs - torch.gather(P, 1, a[..., None].expand(-1, -1, L))) / s.view(d // L, 1, L)
        return (R.pow(2) * wg).sum().item()

    sc = {a: dist(s) for a, s in cands.items()}
    best = min(sc, key=sc.get)
    st = (f"pair balanced, ||Wcol|| spread {(0.5 * lw).std().exp().item():.2f}x, scale " +
          " ".join(f"a={a} {v / sc[0.0]:.3f}" for a, v in sc.items()) + f" -> a={best}")
    return p, (None if best == 0 else cands[best]), st


def clip_drift(D, pos0, c=DRIFT_CLIP):
    """Scale rows of D [N, m] to norm <= c * median row norm. Returns (D_clipped, stats string)."""
    e = D.pow(2).sum(1)
    tot = e.sum().item()
    if tot <= 0:
        return D, "zero"
    nrm = e.sqrt()
    s = (c * nrm.median() / nrm.clamp(min=1e-20)).clamp(max=1.0)
    st = (f"pos0 {e[pos0].sum().item() / tot:.3f} kept {(e * s * s).sum().item() / tot:.3f} "
          f"clipped {(s < 1).float().mean().item():.3f}")
    return D * s[:, None], st


class Stop(Exception):
    pass


def lloyd(X, cent, iters):
    """Lloyd iterations from init cent. X [C,N,L], cent [C,K,L] -> (cent, SSE per codebook [C])."""
    C, N, Ld = X.shape
    K_ = cent.shape[1]
    assign = lambda c: ((c * c).sum(-1)[:, None, :] - 2 * X @ c.transpose(1, 2)).argmin(-1)
    for _ in range(iters):
        a = assign(cent)
        sums = torch.zeros(C, K_, Ld).scatter_add_(1, a[..., None].expand(-1, -1, Ld), X)
        cnt = torch.zeros(C, K_).scatter_add_(1, a, torch.ones(C, N))
        cent = torch.where(cnt[..., None] > 0, sums / cnt.clamp(min=1)[..., None], cent)
    a = assign(cent)
    sse = (X - torch.gather(cent, 1, a[..., None].expand(-1, -1, Ld))).pow(2).sum((1, 2))
    return cent, sse


def pp_init(X, K, g, trials=2 + int(math.log(K))):
    """Greedy k-means++ seeding (as in sklearn), batched over codebooks. X [C,N,L] -> [C,K,L].
    Each new seed: draw `trials` candidates with prob ~ D^2, keep the one that lowers the potential most."""
    C, N, Ld = X.shape
    ar = torch.arange(C)
    xx = (X * X).sum(-1)                                          # C,N
    cent = torch.empty(C, K, Ld)
    cent[:, 0] = X[ar, torch.randint(N, (C,), generator=g)]
    d2 = (X - cent[:, :1]).pow(2).sum(-1)                         # C,N
    for k in range(1, K):
        cand = torch.multinomial(d2 + 1e-12, trials, replacement=True, generator=g)   # C,trials
        cx = X[ar[:, None], cand]                                  # C,trials,L
        dc = (xx[:, None, :] - 2 * cx @ X.transpose(1, 2) + (cx * cx).sum(-1)[..., None]).clamp(min=0)
        nd = torch.minimum(d2[:, None, :], dc)                     # C,trials,N
        best = nd.sum(-1).argmin(-1)
        cent[:, k] = cx[ar, best]
        d2 = nd[ar, best]
    return cent


def kmeans(X, K, iters=20, seed=0):
    """X: [C,N,L] -> (centroids [C,K,L], stats string).
    Two runs, random-sample init and greedy k-means++ init; each codebook
    keeps whichever has the lower SSE on X."""
    g = torch.Generator().manual_seed(seed)
    C, N, Ld = X.shape
    c_r, s_r = lloyd(X, X[:, torch.randperm(N, generator=g)[:K]].clone(), iters)
    c_p, s_p = lloyd(X, pp_init(X, K, g), iters)
    use = s_p < s_r
    st = (f"pp-win {use.float().mean().item():.2f} sse {s_p.sum().item() / s_r.sum().item():.3f}/"
          f"{torch.minimum(s_p, s_r).sum().item() / s_r.sum().item():.3f}")
    return torch.where(use[:, None, None], c_p, c_r), st


def source(n, names):
    """Name of the projection whose input is shared with n (q for k/v, gate for up)."""
    head, last = n.rsplit(".", 1)
    s = head + "." + ALIAS[last] if last in ALIAS else n
    return s if s in names else n


def encode(X, P):
    """Same nearest-prototype rule as lib.LUTLinear.encode. X [N,d] -> codes [N,C]."""
    C, _, Ld = P.shape
    pp = (P * P).sum(-1)[:, None, :]
    out = []
    for s in range(0, X.shape[0], CHUNK):
        xs = X[s:s + CHUNK].reshape(-1, C, Ld).transpose(0, 1)
        out.append((pp - 2 * xs @ P.transpose(1, 2)).argmin(-1).transpose(0, 1))
    return torch.cat(out)


def flat_idx(codes, K):
    return codes + torch.arange(codes.shape[1]) * K


def onehot(idx, CK):
    return torch.zeros(idx.shape[0], CK).scatter_(1, idx, 1.0)


def gram(idx, CK, nb=GRAM_NB):
    """A^T A for one-hot A, using symmetry: only the block-upper triangle (row block p times
    columns from p's start on) is accumulated, (nb+1)/(2nb) of the dense FLOPs, then mirrored."""
    G = torch.zeros(CK, CK)
    bs = -(-CK // nb)
    edges = list(range(0, CK, bs)) + [CK]
    for s in range(0, idx.shape[0], CHUNK):
        oh = onehot(idx[s:s + CHUNK], CK)
        for a, b in zip(edges[:-1], edges[1:]):
            G[a:b, a:].addmm_(oh[:, a:b].T, oh[:, a:])
    U = G.triu(1)        # strict upper triangle is complete; lower part is partial/zero
    G.triu_()
    G.add_(U.T)
    del U
    return G


def at_mul(idx, X, CK, W=None, add=None):
    """A^T Y with Y = X (or X W^T if W given) [+ add], chunked."""
    B = torch.zeros(CK, X.shape[1] if W is None else W.shape[0])
    for s in range(0, idx.shape[0], CHUNK):
        oh = onehot(idx[s:s + CHUNK], CK)
        ys = X[s:s + CHUNK]
        if W is not None:
            ys = ys @ W.T
        if add is not None:
            ys = ys + add[s:s + CHUNK]
        B.addmm_(oh.T, ys)
    return B


def chol(G, lam):
    G.diagonal().add_(lam)
    Lc = torch.linalg.cholesky(G)
    G.diagonal().sub_(lam)
    return Lc


def table0(P, W):
    C, K_, Ld = P.shape
    m = W.shape[0]
    return torch.einsum("ckl,mcl->ckm", P, W.view(m, C, Ld)).reshape(C * K_, m)


def cell_means(idx, X, P, kappa=None):
    """Per-(codebook, code) mean of X's own subspace over the tokens in that cell, shrunk toward P
    with kappa pseudo-tokens (empty/rare cells fall back to P). idx [N, C] flat codes, X [N, d]."""
    kappa = KAPPA if kappa is None else kappa
    C, K_, Ld = P.shape
    fi = idx.reshape(-1)
    S = torch.zeros(C * K_, Ld).index_add_(0, fi, X.reshape(-1, Ld))
    n = torch.bincount(fi, minlength=C * K_).float()
    return ((S + kappa * P.reshape(-1, Ld)) / (n + kappa)[:, None]).view(C, K_, Ld)


def pblk(P):
    """Block prototype matrix [C*K, d]: row (c,k) holds P[c,k] in columns c*L:(c+1)*L."""
    C, K_, Ld = P.shape
    B = torch.zeros(C, K_, C, Ld)
    ar = torch.arange(C)
    B[ar, :, ar, :] = P
    return B.reshape(C * K_, C * Ld)


def ptype(n):
    return n.rsplit(".", 1)[1]


def bits_of(n):
    return BITS.get(ptype(n), 8)


def quant(T, C, bits):
    """Same quantize/dequantize as lib.LUTLinear (for logging only). T [C*K, m]."""
    Tr = T.reshape(C, -1, T.shape[1])
    qmax = 2 ** (bits - 1) - 1
    r = Tr.abs().amax(dim=(0, 1)).clamp(min=1e-12)
    Tn = Tr / r
    s = Tn.abs().amax(dim=(1, 2)).clamp(min=1e-12) / qmax
    return ((Tn / s[:, None, None]).round().clamp(-qmax - 1, qmax) * s[:, None, None] * r).reshape(T.shape)


def center(T, C):
    """Subtract the per-(codebook, column) midrange over codes; return (T_centered, bias [m]).
    Output-preserving because each token sums exactly one row per codebook."""
    Tr = T.reshape(C, -1, T.shape[1])
    mid = (Tr.amax(1) + Tr.amin(1)) / 2
    return (Tr - mid[:, None, :]).reshape(T.shape), mid.sum(0)


def layer_of(n):
    return int(n.split(".layers.")[1].split(".")[0])


@torch.no_grad()
def first_layer_inputs(layer0, model, calib):
    """Hidden states and kwargs entering decoder layer 0, per calibration batch."""
    hs, kws = [], []

    def hook(m, args, kwargs):
        kw = dict(kwargs)
        h = args[0] if args else kw.pop("hidden_states")
        hs.append(h.detach().clone())
        kws.append(kw)
        raise Stop

    hk = layer0.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        for b in calib.split(BS):
            try:
                model(b, use_cache=False)
            except Stop:
                pass
    finally:
        hk.remove()
    return hs, kws


@torch.no_grad()
def run_layer(layer, hs, kws, grab=(), stop_at=None):
    """Run hidden states through one decoder layer. Returns (outputs, {rel_name: inputs [N,d]}).
    If stop_at is given, the forward is aborted at that submodule (no outputs)."""
    got = {g: [] for g in grab}
    hooks = []
    for g in grab:
        def hk(m, i, g=g):
            got[g].append(i[0].reshape(-1, i[0].shape[-1]).float().clone())
            if g == stop_at:
                raise Stop
        hooks.append(layer.get_submodule(g).register_forward_pre_hook(hk))
    outs = []
    try:
        for h, kw in zip(hs, kws):
            try:
                o = layer(h, **kw)
                outs.append(o[0] if isinstance(o, tuple) else o)
            except Stop:
                pass
    finally:
        for x in hooks:
            x.remove()
    return outs, {g: torch.cat(v) for g, v in got.items()}


@torch.no_grad()
def fit_group(Xc, Xe, Ws, log=None, add=None):
    """Shared-input projections. Xc: converted-model input (codes), Xe: exact input (target).
    Ws: list of (name, W [m,d]). add: {name: [N, m]} extra target (residual drift).
    Returns P, {name: T [C*K, m]}."""
    add = add or {}
    N, d = Xc.shape
    tt = [time.time()]
    sub = Xc if N <= KM_N else Xc[torch.randperm(N, generator=torch.Generator().manual_seed(1))[:KM_N]]
    P, kst = kmeans(sub.reshape(sub.shape[0], d // L, L).transpose(0, 1).contiguous(), K)
    KM_LOG.append(f"{ptype(Ws[0][0]).split('_')[0]} {kst}")
    del sub
    C = P.shape[0]
    CK = C * K
    idx = flat_idx(encode(Xc, P), K)
    # ridge prior centre = per-cell mean of the EXACT input (the target's input), not the
    # converted-input k-means centroid P. The encoder still uses P.
    Pe = cell_means(idx, Xe, P)
    tt.append(time.time())
    G = gram(idx, CK)
    tt.append(time.time())
    Ts = {}
    by_lam = {}
    for n, W in Ws:
        by_lam.setdefault(BETA[ptype(n)] * N / K, []).append((n, W))
    for lam, grp in by_lam.items():
        Lc = chol(G, lam)
        if d < sum(W.shape[0] for _, W in grp):
            M = torch.cholesky_solve(at_mul(idx, Xe, CK) + lam * pblk(Pe), Lc)
            for n, W in grp:
                Ts[n] = M @ W.T
                if n in add:
                    Ts[n] += torch.cholesky_solve(at_mul(idx, add[n], CK), Lc)
            del M
        else:
            for n, W in grp:
                Ts[n] = torch.cholesky_solve(at_mul(idx, Xe, CK, W, add.get(n)) + lam * table0(Pe, W), Lc)
        del Lc
    tt.append(time.time())
    if log is not None:
        s = slice(0, 1024)
        dr = ((Xc[s] - Xe[s]).pow(2).sum() / Xe[s].pow(2).sum()).item()
        parts = []
        for n, W in Ws:
            Ye = Xe[s] @ W.T
            yn = Ye.pow(2).sum().item()
            e = lambda Tf, bb=0.0: round((F.embedding_bag(idx[s], Tf, mode="sum") + bb - Ye)
                                         .pow(2).sum().item() / yn, 4)
            ex = round((Xc[s] @ W.T - Ye).pow(2).sum().item() / yn, 4)
            b = bits_of(n)
            Tc, bc = center(Ts[n], C)
            parts.append(f"{ptype(n)} exactW {ex} PWt {e(table0(P, W))} PeWt {e(table0(Pe, W))} refit {e(Ts[n])} "
                         f"c-int{b} {e(quant(Tc, C, b), bc)}")
            if n in add:   # drift size, and refit error against the full (drift-corrected) target
                Dn = add[n][s]
                Yt = Ye + Dn
                et = (F.embedding_bag(idx[s], Ts[n], mode="sum") - Yt).pow(2).sum().item()
                e0 = (F.embedding_bag(idx[s], table0(P, W), mode="sum") - Yt).pow(2).sum().item()
                parts[-1] += (f" resid {Dn.pow(2).sum().item() / yn:.4f} vs-tgt PWt {e0 / yn:.4f} "
                              f"refit {et / yn:.4f}")
            del Tc, bc
        tm = " ".join(f"{a}={b - c:.1f}s" for a, b, c in zip(("kmeans+enc", "gram", "solve"), tt[1:], tt))
        print(f"[seq] L{log} N={N} drift {dr:.4f} [{tm}] | " + " | ".join(parts) +
              f" | log {time.time() - tt[-1]:.1f}s", flush=True)
    return P, Ts


def apply(mod, X):
    """mod(X) on [N, d] rows in chunks (LUTLinear.encode materializes [C, N, K])."""
    return torch.cat([mod(X[s:s + 2048]) for s in range(0, X.shape[0], 2048)])


def flat(hs):
    return torch.cat([h.reshape(-1, h.shape[-1]) for h in hs])


def unflat(x, like):
    sizes = [h.shape[0] * h.shape[1] for h in like]
    return [t.reshape(h.shape) for t, h in zip(x.split(sizes), like)]


QR, OR, GR, DR = "self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"


@torch.no_grad()
def manual_ok(layer, he, he_next, Xe_all, n=512):
    """Check the hand-written post-attention part of the layer against the real forward
    (exact stream, nothing installed yet in this layer)."""
    try:
        if set(Xe_all) != {QR, OR, GR, DR}:
            return False
        h = flat(he)[:n]
        rel = lambda a, b: ((a - b).pow(2).sum() / b.pow(2).sum().clamp(min=1e-20)).item()
        e0 = rel(layer.input_layernorm(h), Xe_all[QR][:n])
        h1 = h + layer.self_attn.o_proj(Xe_all[OR][:n])
        xg = layer.post_attention_layernorm(h1)
        e1 = rel(xg, Xe_all[GR][:n])
        xd = layer.mlp.act_fn(layer.mlp.gate_proj(xg)) * layer.mlp.up_proj(xg)
        e2 = rel(xd, Xe_all[DR][:n])
        e3 = rel(h1 + layer.mlp.down_proj(xd), flat(he_next)[:n])
        ok = max(e0, e1, e2, e3) < 1e-6
        print(f"[seq] manual-layer check errs {e0:.2e} {e1:.2e} {e2:.2e} {e3:.2e} -> "
              f"{'manual' if ok else 'full forwards'}", flush=True)
        return ok
    except Exception as ex:
        print(f"[seq] manual-layer check failed ({ex!r}) -> full forwards", flush=True)
        return False


@torch.no_grad()
def final_hidden(base, ids):
    """Post-final-norm hidden states [N, d] of the decoder stack (fp32), 2 sequences at a time."""
    return torch.cat([base(input_ids=b, use_cache=False).last_hidden_state.float().reshape(-1, base.norm.weight.numel())
                      for b in ids.split(2)])


@torch.no_grad()
def target_probs(ctx, hold):
    """Target (Qwen3-1.7B) next-token probabilities [n_tok, V] (fp16) on the held-out sequences,
    computed as prepare.py does for val (bf16 model, softmax in fp32). The target is freed afterwards."""
    tf = time.time()
    tgt = ctx["load_target"]()
    tl = time.time() - tf
    out = []
    for b in hold.split(1):   # one sequence at a time keeps the fp32 logits at ~155 MB
        lg = tgt(input_ids=b, use_cache=False).logits.float()
        out.append(F.softmax(lg, -1).half().reshape(-1, lg.shape[-1]))
        del lg
    pt = torch.cat(out)
    del tgt, out
    gc.collect()
    print(f"[tgt] target load {tl:.1f}s, forward {time.time() - tf - tl:.1f}s, {pt.shape[0]} tok", flush=True)
    return pt


@torch.no_grad()
def pick_temperature(model, base, hold, he_hold, pt=None, chunk=128):
    """Choose t in T_GRID maximizing held-out E[sum_v min(p_ref, softmax(logits_c / t))] and divide the
    final RMSNorm weight by it (exact logit scaling: lm_head is linear without bias).
    p_ref = the target's probabilities pt if given (the val metric), else the exact 0.6B's."""
    tf = time.time()
    hc = final_hidden(base, hold)
    head = model.get_output_embeddings()
    n = hc.shape[0]
    agree = torch.zeros(len(T_GRID), dtype=torch.float64)
    agree_t = torch.zeros(len(T_GRID), dtype=torch.float64)
    greedy = kl = greedy_t = 0.0
    for s in range(0, n, chunk):
        lpe = F.log_softmax(head(he_hold[s:s + chunk]).float(), -1)
        p = lpe.exp()
        lc = head(hc[s:s + chunk]).float()
        ptc = None if pt is None else pt[s:s + chunk].float()
        for i, t in enumerate(T_GRID):
            q = F.softmax(lc / t, -1)
            agree[i] += torch.minimum(p, q).sum().item()
            if ptc is not None:
                agree_t[i] += torch.minimum(ptc, q).sum().item()
            del q
        greedy += (lc.argmax(-1) == lpe.argmax(-1)).sum().item()
        if ptc is not None:
            greedy_t += (lc.argmax(-1) == ptc.argmax(-1)).sum().item()
        kl += (p * (lpe - F.log_softmax(lc, -1))).sum().item()
        del lpe, p, lc, ptc
    agree /= n
    agree_t /= n
    sel = agree if pt is None else agree_t
    bi = int(sel.argmax())
    t = T_GRID[bi]
    dr = ((hc - he_hold).pow(2).sum() / he_hold.pow(2).sum()).item()
    base.norm.weight.data.div_(t)
    fmt = lambda a: " ".join(f"t={tt}:{v:.4f}" for tt, v in zip(T_GRID, a.tolist()))
    print(f"[temp] held-out {n} tok, final post-norm drift {dr:.4f}, greedy {greedy / n:.4f}, KL(exact||q) {kl / n:.3f} | agree-exact "
          + fmt(agree)
          + ("" if pt is None else f" | greedy-tgt {greedy_t / n:.4f} agree-tgt " + fmt(agree_t))
          + f" -> t={t} by {'exact' if pt is None else 'target'} (+{sel[bi].item() - sel[T_GRID.index(1.0)].item():.4f} vs t=1)"
          + f" ({time.time() - tf:.1f}s)", flush=True)


@torch.no_grad()
def build(model, calib, ctx):
    names = ctx["names"]
    t0 = time.time()
    layers = sorted({layer_of(n) for n in names})
    pre = names[0].split(".layers.")[0] + ".layers."
    base = model.get_submodule(names[0].split(".layers.")[0])
    hold = calib[NSEQ:NSEQ + HOLD]
    he_hold = final_hidden(base, hold) if hold.shape[0] else None   # exact model, before any install
    hc, kws = first_layer_inputs(model.get_submodule(pre + str(layers[0])), model, calib[:NSEQ])
    he = [h.clone() for h in hc]
    # position-0 mask in flat (batch-major) token order
    pos0 = torch.cat([torch.arange(h.shape[1]).repeat(h.shape[0]) for h in hc]) == 0
    manual = None
    for li in layers:
        if INJ is not None and li in INJ.points:   # both streams see the injected residual entering layer li
            hc = INJ.add(li, hc); he = INJ.add(li, he)
        lp = pre + str(li)
        layer = model.get_submodule(lp)
        lnames = [n for n in names if layer_of(n) == li]
        groups = {}
        for n in lnames:
            groups.setdefault(source(n, names), []).append(n)
        rel = {s: s[len(lp) + 1:] for s in groups}
        # exact stream: inputs to every group source + next exact hidden state (before any install)
        tf = time.time()
        he_next, Xe_all = run_layer(layer, he, kws, grab=list(rel.values()))
        t_ex, t_cv = time.time() - tf, 0.0
        if manual is None:
            manual = manual_ok(layer, he, he_next, Xe_all)
        use_manual = manual and set(rel.values()) == {QR, OR, GR, DR}
        cur = {}
        dstats = []
        # permutation of the MLP intermediate dim (gate/up output columns, down input channels)
        # plus a free per-channel scaling of that dim (up_proj rows x s, down_proj columns / s)
        perm = dscale = None
        gsrc = [s for s, r in rel.items() if r == GR]
        if (PAIR_DOWN and DR in rel.values() and gsrc
                and {ptype(n) for n in groups[gsrc[0]]} == {"gate_proj", "up_proj"}):
            tf = time.time()
            perm, dscale, pst = choose_perm(Xe_all[DR], layer.get_submodule(DR).weight.data.float())
            if perm is not None:
                Xe_all[DR] = Xe_all[DR][:, perm].contiguous()
            if dscale is not None:
                Xe_all[DR].mul_(dscale)
            dstats.append(pst + f" ({time.time() - tf:.1f}s)")
        for src, gnames in groups.items():
            r = rel[src]
            tf = time.time()
            if use_manual and r == QR:
                Xc = apply(layer.input_layernorm, flat(hc))
            elif use_manual and r == GR:     # o_proj is installed by now
                cur["h1"] = flat(hc) + apply(layer.self_attn.o_proj, cur.pop(OR))
                Xc = apply(layer.post_attention_layernorm, cur["h1"])
            elif use_manual and r == DR:     # gate/up installed by now
                xg = cur.pop(GR)
                Xc = apply(lambda x: layer.mlp.act_fn(layer.mlp.gate_proj(x)) * layer.mlp.up_proj(x), xg)
                del xg
            else:
                _, xc = run_layer(layer, hc, kws, grab=[r], stop_at=r)
                Xc = xc[r]
            t_cv += time.time() - tf
            if use_manual and r in (OR, GR, DR):
                cur[r] = Xc
            Xe = Xe_all.pop(r)
            Ws = []
            for n in gnames:
                W = model.get_submodule(n).weight.data.float()
                if perm is not None and ptype(n) in ("gate_proj", "up_proj"):
                    W = W[perm]
                    if dscale is not None and ptype(n) == "up_proj":
                        W = W * dscale[:, None]      # up's output channel j (= down's input j) scaled by s_j
                elif perm is not None and ptype(n) == "down_proj":
                    W = W[:, perm]
                    if dscale is not None:
                        W = W / dscale[None, :]      # exact compensation: W' x' = W x
                Ws.append((n, W))
            add = {}
            if use_manual and r == OR:
                # exact h1 = h_e + o(Xe_o); o's table also tries to cancel the incoming drift h_e - h_c
                hef = flat(he)
                cur["h1e"] = hef + Xe @ Ws[0][1].T
                if RESID.get("o_proj"):
                    D, st = clip_drift(hef - flat(hc), pos0)
                    add[gnames[0]] = RESID["o_proj"] * D
                    dstats.append("o " + st)
                    del D
                del hef
            elif use_manual and r == DR:
                h1e = cur.pop("h1e")
                if RESID.get("down_proj"):
                    D, st = clip_drift(h1e - cur["h1"], pos0)
                    add[gnames[0]] = RESID["down_proj"] * D
                    dstats.append("down " + st)
                    del D
                del h1e
            P, Ts = fit_group(Xc, Xe, Ws, log=li if li in LOG_LAYERS else None, add=add)
            del Xc, Xe, Ws, add
            C = P.shape[0]
            for n in gnames:
                T, bias = center(Ts.pop(n), C)
                yield n, dict(P=P, T=T.reshape(C, K, -1).contiguous(), bits=bits_of(n), bias=bias)
        he = he_next
        hd = hd1 = float("nan")
        if li != layers[-1]:
            tf = time.time()
            if use_manual:                   # down_proj installed by now
                hc = unflat(cur.pop("h1") + apply(layer.mlp.down_proj, cur.pop(DR)), hc)
            else:
                hc, _ = run_layer(layer, hc, kws)
            t_cv += time.time() - tf
            hef = flat(he)
            dd = (flat(hc) - hef).pow(2).sum(1)
            ee = hef.pow(2).sum(1)
            hd = (dd.sum() / ee.sum()).item()
            hd1 = (dd[~pos0].sum() / ee[~pos0].sum()).item()   # without the position-0 sink tokens
            del hef, dd, ee
        cur.clear()
        print(f"[seq] layer {li} done at {time.time() - t0:.0f}s (exact fwd {t_ex:.1f}s, "
              f"converted fwds {t_cv:.1f}s) resid drift {hd:.4f} no-pos0 {hd1:.4f} | drift tgt: "
              + "; ".join(dstats) + " | km " + ", ".join(KM_LOG), flush=True)
        KM_LOG.clear()
    del hc, he, kws
    if he_hold is not None:   # every projection is installed by now (the evaluator installs before resuming us)
        gc.collect()
        pt = None
        if TARGET_TEMP and time.time() - t0 < TGT_GUARD_S:
            try:
                pt = target_probs(ctx, hold)
                vo = model.get_output_embeddings().weight.shape[0]
                if tuple(pt.shape) != (he_hold.shape[0], vo):
                    print(f"[tgt] shape {tuple(pt.shape)} != ({he_hold.shape[0]}, {vo}) -> exact reference", flush=True)
                    pt = None
            except Exception as ex:   # fall back to the exact reference rather than crash
                print(f"[tgt] failed ({ex!r}) -> exact reference", flush=True)
                pt = None
        else:
            print(f"[tgt] skipped at {time.time() - t0:.0f}s -> exact reference", flush=True)
        pick_temperature(model, base, hold, he_hold, pt)
        del pt
