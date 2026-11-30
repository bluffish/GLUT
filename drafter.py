"""GLUT lookup-table drafter build.

build(model, calib, ctx) is a generator that yields (projection_name, spec) for every
projection in ctx["names"]. Each spec is installed into `model` immediately, so later
layers calibrate on the already-converted model.
spec = dict(P=[C,K,L] prototypes, T=[C,K,m] table, bits=4|8|16,
            bias=None|[m], in_scale=None|[d], had_block=0|power of 2)

At run time every projection y = x W^T is replaced by product quantization: x is split
into C = d/L chunks of L dims, each chunk is encoded as its nearest of K prototypes, and
y = bias + sum_c T[c, code_c]. No weight multiplies remain.

Method
  * Prototypes: k-means per chunk on a KM_N-token subsample, run from a random-sample init
    and from k-means++ seeding, keeping the lower-distortion result per codebook.
  * Tables: ridge regression with the codes fixed,
        T = argmin ||A T - Y||^2 + lam ||T - Pe W^T||^2,  A = one-hot codes [N, C*K],
    lam = beta * N/K, and Pe the per-cell mean of the exact input (shrunk toward P with
    KAPPA pseudo-tokens).
  * Sequential calibration: two hidden-state streams run through the decoder layer by layer,
    the exact model (h_e) and the partially converted model (h_c). Codes come from the
    converted input (what the encoder sees at run time). Targets are the exact outputs, so
    the tables also absorb error from earlier converted projections. Stage order within a
    layer: q/k/v -> o -> gate/up -> down.
  * Residual-drift correction: o_proj and down_proj write into the residual stream, so their
    targets add RESID * (h_e - h_c). The drift target is clipped per token at DRIFT_CLIP x
    the median norm, so a few massive-activation tokens (the position-0 attention sink) do
    not dominate the fit.
  * Free reparametrization of the MLP intermediate dim: a permutation that groups channels
    in OPQ-style balanced groups, and a per-channel scale s_j = ||W_down[:, j]|| so that
    down_proj's encoder uses output-weighted distance. Both leave the dense function exact.
  * Per-codebook midrange centering of tables into a bias, for finer int8 steps.
  * Output temperature: HOLD calibration sequences are held out of every fit. The final
    RMSNorm weight is divided by the t in T_GRID that maximizes agreement with the target's
    (Qwen3-1.7B) probabilities on them.
  * Data: NSEQ calibration sequences plus up to NMORE extra training sequences
    (ctx["more_ids"]), 256 tokens each.

Speed: shared-input projections (q/k/v, gate/up) are solved once, the Gram A^T A is
accumulated on its block-upper triangle only, and the converted stream is advanced by hand
after the o stage (checked against the real layer at the first layer).
"""
import gc
import math
import time
import torch
import torch.nn.functional as F
import ctypes
from scipy.linalg import lapack

L, K, NSEQ, BS = 4, 16, 60, 4   # L4 K16 int8 fits the 0.1406 budget; HOLD of the NSEQ are held out
HOLD = 4   # calibration sequences held out of all fitting, used only to pick the output temperature
NMORE = 512   # extra training sequences from ctx["more_ids"] (N = 146432 fitting tokens with all 512)
T_GRID = (0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.35, 1.5)   # finer near 1
TARGET_TEMP = True   # pick t against the target's (1.7B) probabilities on the held-out sequences
TGT_GUARD_S = 3000   # skip loading the target if the build has already used this many seconds (limit 3600 s)
KM_N = 4096   # k-means subsample size
GRAM_NB = 8   # column blocks for the symmetric Gram (computes 9/16 of the dense product)
BITS = {}   # per-projection table bits (default int8)
BETA = {"q_proj": 1 / 3, "k_proj": 1 / 3, "v_proj": 1 / 3, "o_proj": 1.0,   # ridge prior strength per projection
        "gate_proj": 1 / 3, "up_proj": 1 / 3, "down_proj": 1.0}              # lam = beta * N/K
CHUNK = 1024
ALIAS = {"k_proj": "q_proj", "v_proj": "q_proj", "up_proj": "gate_proj"}  # share inputs
RESID = {"o_proj": 1.0, "down_proj": 1.0}   # fraction of residual-stream drift the tables try to cancel
KAPPA = 16.0   # pseudo-count pulling the exact-input cell means toward P (only matters for rare cells)
DRIFT_CLIP = 4.0   # per-token drift-target norm clipped at this multiple of the median norm
PAIR_DOWN = True   # choose down_proj's channel pairing (via a free permutation of the MLP intermediate dim)
KM_LOG = []   # per-group k-means init stats, printed once per layer
KM_IT = 20   # Lloyd iterations per k-means run
HAD = {}   # group-source projection type -> blockwise Hadamard size applied in the encoder (adds only, no bytes)
PRIOR_ONLY = False   # beta -> infinity for layers >= LATE_FROM (not in SINK_KEEP): tables = cell-mean exact input x W, no ridge solve
SINK_KEEP = ()   # layers that always keep the base BETA (e.g. the sink-writing layer 2), whatever LATE_FROM says
LATE_BETA_SCALE, LATE_FROM = 1.0, 3   # ridge prior multiplier for layers >= LATE_FROM (sink layers keep BETA)
PRIOR_EXCL_POS0 = False   # ridge prior centre: per-cell mean of the exact input over non-position-0 tokens only
INSCALE = ()   # group-source projection types whose encoder scales input channel j by s_j ~ ||W[:, j]|| (output-weighted metric)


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


def choose_perm(X, W, n=KM_N):
    """Channel grouping + encoder scaling for an L-dim PQ of input X [N, d] feeding W [m, d].
    Returns (perm or None, scale [d] in permuted order or None, stats).
    Log-balanced grouping (balanced_groups). The scale s_j = ||W[:, j]||
    (geometric mean 1) makes the Euclidean k-means/encoder metric the output-weighted one."""
    N, d = X.shape
    if d % L:
        return None, None, "pair n/a"
    sub = X[torch.randperm(N, generator=torch.Generator().manual_seed(2))[:n]]
    wc = W.pow(2).sum(0)                       # ||W[:, j]||^2
    p = balanced_groups(sub.pow(2).mean(0) * wc, L)
    lw = wc[p].clamp(min=wc.max().item() * 1e-8).log()
    return p, (0.5 * (lw - lw.mean())).exp().clamp(1e-3, 1e3), "pair balanced scale a=1 (fixed)"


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
    def assign(c, bs=128):   # codebooks in blocks of bs: same result, bounded [bs, N, K] temporaries
        return torch.cat([((c[i:i + bs] * c[i:i + bs]).sum(-1)[:, None, :] - 2 * X[i:i + bs] @ c[i:i + bs].transpose(1, 2)).argmin(-1)
                          for i in range(0, C, bs)])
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
    # mirror the complete upper blocks into the lower ones in place (no full-size temporary; same values
    # as the original triu/add mirror). Diagonal blocks were accumulated in full.
    blocks = list(zip(edges[:-1], edges[1:]))
    for i, (a, b) in enumerate(blocks):
        for c, e in blocks[i + 1:]:
            G[c:e, a:b] = G[a:b, c:e].T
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


def cell_means(idx, X, P, kappa=None, mask=None):
    """Per-(codebook, code) mean of X's own subspace over the tokens in that cell, shrunk toward P
    with kappa pseudo-tokens (empty/rare cells fall back to P). idx [N, C] flat codes, X [N, d]."""
    kappa = KAPPA if kappa is None else kappa
    C, K_, Ld = P.shape
    if mask is not None:   # only these tokens contribute to the cell means
        idx, X = idx[mask], X[mask]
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
    return BITS.get(n, BITS.get(ptype(n), 8))   # full projection name first, then projection type


def center(T, C):
    """Subtract the per-(codebook, column) midrange over codes; return (T_centered, bias [m]).
    Output-preserving because each token sums exactly one row per codebook."""
    Tr = T.reshape(C, -1, T.shape[1])
    mid = (Tr.amax(1) + Tr.amin(1)) / 2
    return (Tr - mid[:, None, :]).reshape(T.shape), mid.sum(0)


def fwht(x, b):
    """Blockwise normalized Walsh-Hadamard transform over the last dim (same as lib.fwht; self-inverse)."""
    sh = x.shape
    x = x.reshape(-1, sh[-1] // b, b)
    h = 1
    while h < b:
        x = x.view(x.shape[0], x.shape[1], -1, 2, h)
        a, c = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a + c, a - c), dim=-2)
        h *= 2
    return x.reshape(sh) / math.sqrt(b)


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
def fit_group(Xc, Xe, Ws, add=None, tok_mask=None):
    """Shared-input projections. Xc: converted-model input (codes), Xe: exact input (target).
    Ws: list of (name, W [m,d]). add: {name: [N, m]} extra target (residual drift).
    Returns P, {name: T [C*K, m]}."""
    add = add or {}
    N, d = Xc.shape
    sub = Xc if N <= KM_N else Xc[torch.randperm(N, generator=torch.Generator().manual_seed(1))[:KM_N]]
    P, kst = kmeans(sub.reshape(sub.shape[0], d // L, L).transpose(0, 1).contiguous(), K, iters=KM_IT)
    KM_LOG.append(f"{ptype(Ws[0][0]).split('_')[0]} {kst}")
    del sub
    C = P.shape[0]
    CK = C * K
    idx = flat_idx(encode(Xc, P), K)
    # ridge prior centre = per-cell mean of the EXACT input (the target's input), not the
    # converted-input k-means centroid P. The encoder still uses P.
    Pe = cell_means(idx, Xe, P, mask=tok_mask)
    lyr = layer_of(Ws[0][0])
    if PRIOR_ONLY and lyr >= LATE_FROM and lyr not in SINK_KEEP:   # limit of the ridge fit as lam -> inf
        return P, {n: table0(Pe, W) for n, W in Ws}
    G = gram(idx, CK)
    Ts = {}
    by_lam = {}
    for n, W in Ws:
        by_lam.setdefault(BETA[ptype(n)] * (LATE_BETA_SCALE if layer_of(n) >= LATE_FROM and layer_of(n) not in SINK_KEEP else 1.0) * N / K, []).append((n, W))
    single = len(by_lam) == 1
    for lam, grp in by_lam.items():
        if single:   # memory: factor G in place with LAPACK (G is not needed again); upper triangle (C order) = L^T
            G.diagonal().add_(lam)
            _, info = lapack.spotrf(G.numpy().T, lower=1, clean=0, overwrite_a=1)
            assert info == 0, f"spotrf info {info}"
            Lc, up = G, True
        else:
            Lc, up = chol(G, lam), False
        if d < sum(W.shape[0] for _, W in grp):
            M = torch.cholesky_solve(at_mul(idx, Xe, CK) + lam * pblk(Pe), Lc, upper=up)
            for n, W in grp:
                Ts[n] = M @ W.T
                if n in add:
                    Ts[n] += torch.cholesky_solve(at_mul(idx, add[n], CK), Lc, upper=up)
            del M
        else:
            for n, W in grp:
                Ts[n] = torch.cholesky_solve(at_mul(idx, Xe, CK, W, add.get(n)) + lam * table0(Pe, W), Lc, upper=up)
        del Lc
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
    fit_ids = torch.cat([calib[:NSEQ], torch.as_tensor(ctx.get("more_ids", calib[:0]))[:NMORE].to(calib)])
    hc, kws = first_layer_inputs(model.get_submodule(pre + str(layers[0])), model, fit_ids)
    he = [h.clone() for h in hc]
    # position-0 mask in flat (batch-major) token order
    pos0 = torch.cat([torch.arange(h.shape[1]).repeat(h.shape[0]) for h in hc]) == 0
    manual = None
    for li in layers:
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
            # optional encoder transform x -> H (s * x): the encoder sees the transformed input and the tables
            # are fit against W' = (W / s) H, which leaves y = W x exact (H is symmetric and self-inverse)
            st_ = ptype(src)
            had = HAD.get(st_, 0)
            isc = None
            if st_ in INSCALE and st_ != "down_proj":
                wc = sum(W.pow(2).sum(0) for _, W in Ws)
                lw = wc.clamp(min=wc.max().item() * 1e-8).log()
                isc = (0.5 * (lw - lw.mean())).exp().clamp(1e-3, 1e3)
            if had or isc is not None:
                tfx = lambda X: fwht(X * isc if isc is not None else X, had) if had else X * isc
                tfw = lambda W: fwht(W / isc if isc is not None else W, had) if had else W / isc
                P, Ts = fit_group(tfx(Xc), tfx(Xe), [(n, tfw(W)) for n, W in Ws], add, tok_mask=(~pos0 if PRIOR_EXCL_POS0 else None))
            else:
                P, Ts = fit_group(Xc, Xe, Ws, add, tok_mask=(~pos0 if PRIOR_EXCL_POS0 else None))
            del Xc, Xe, Ws, add
            C = P.shape[0]
            for n in gnames:
                if bits_of(n) == 16:   # fp16 tables: no midrange centering (keeps ordinary entries near 0, where fp16 is precise)
                    T, bias = Ts.pop(n), None
                else:
                    T, bias = center(Ts.pop(n), C)
                yield n, dict(P=P, T=T.reshape(C, K, -1).contiguous(), bits=bits_of(n), bias=bias, in_scale=isc, had_block=had)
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
        gc.collect()
        ctypes.CDLL("libc.so.6").malloc_trim(0)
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


# ---- hillclimb overrides (GLUT_HP='{"NAME": value, ...}'); BETA_SCALE multiplies every BETA ----
import json as _json, os as _os
_HP = _json.loads(_os.environ.get("GLUT_HP", "{}"))
for _k, _v in _HP.items():
    if _k == "BETA_SCALE":
        BETA = {k: v * _v for k, v in BETA.items()}
    elif _k == "T_GRID":
        T_GRID = tuple(_v)
    else:
        assert _k in globals(), f"unknown hyperparameter {_k}"
        globals()[_k] = _v
if _HP:
    print("[hp] overrides", _HP, flush=True)
