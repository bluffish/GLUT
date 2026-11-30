"""Target-feature head. build(train, ctx) -> spec dict for the head evaluator.

Input: the target's (Qwen3-1.7B) final hidden state k positions back (lag k = 1..4),
standardized (in_scale = 1/sd) and product-quantized in 2-dim chunks with K = 64 prototypes.
Output: a correction added to the LUT drafter's final hidden state before the lm_head.

Training: a dense map W (2048x1024) + bias on the decoded quantized input
z = (P[code] - mu)/sd, plus a low-rank per-cell embedding (sum_c A[c, code_c]) U, trained
with Adam on a smoothed alpha loss over random lags, with early stopping on held-out
training sequences. Both parts are exported exactly as int8 tables
T[c,k] = z(P[c,k]) W_c + b/C + A[c,k] U, so the head is lookup-only at run time.
  * per-lag gains, trained jointly with W
  * cosine learning-rate decay
  * per-lag input dropout (stronger at larger lags) and chunk dropout on the embedding
  * lag 1 uses a KL -> alpha curriculum (CE weight decays to 0 at 60% of training)
  * per-lag output temperature picked on held-out sequences with the int8 tables
"""
import time, math, torch, torch.nn.functional as F

L, K, LR, EPOCHS, B, NH, GLR = 2, 64, 5e-4, 8, 512, 16, 3e-3
RE = 64   # per-cell embedding rank
DROP, TRM = (0.15, 0.25, 0.45, 0.6), slice(100, 116)   # per-lag input dropout; in-sample train monitor seqs (non-calib)
ADROP = (0.5, 0.5, 0.5, 0.6)   # per-lag chunk dropout on the embedding A (floor 0.5)
KLW, KL_END = (0.5, 0.0, 0.0, 0.0), 0.6   # per-lag initial CE weight (lag 1 only), linear decay to 0 at frac KL_END
KM_N, KM_IT, KM_G = 12288, 16, 128   # k-means samples, iterations, chunks per group

def q8(T):  # same int8 quantization as the evaluator
    r = T.abs().amax((0, 1)).clamp(min=1e-12); Tn = T / r; s = Tn.abs().amax((1, 2)).clamp(min=1e-12) / 127
    return (Tn / s[:, None, None]).round().clamp(-128, 127) * s[:, None, None] * r

def build(train, ctx):
    t0 = time.time(); torch.manual_seed(ctx["seed"])
    Ht, Hd, TP, TI, E = train["Ht"], train["Hd"], train["TP"], train["TI"].long(), train["E"]
    S, Tn, DT = Ht.shape; DD = Hd.shape[-1]; C = DT // L; lags = list(ctx["lags"])
    V = torch.unique(TI.flatten()); remap = torch.full((E.shape[0],), -1, dtype=torch.long); remap[V] = torch.arange(len(V))
    EV = E[V].contiguous(); TI = remap[TI]
    print(f"vocab subset {len(V)}, C {C}", flush=True)
    # k-means prototypes per 2-D chunk in STANDARDIZED coordinates (x * in_scale, in_scale = 1/sd as the evaluator
    # applies it: fp16-rounded), K=64, on a subsample of target hidden states (chunk groups to bound memory)
    X = Ht[:-NH].reshape(-1, DT)[torch.randperm((S - NH) * Tn)[:KM_N]].float()
    isc = (1.0 / X.std(0).clamp(min=1e-3)).half().float()
    rr = (isc.view(C, L).amax(1) / isc.view(C, L).amin(1)).quantile(torch.tensor([0.5, 0.9, 0.99]))
    print(f"raw sd ratio within pairs p50/p90/p99 {[round(v, 2) for v in rr.tolist()]}", flush=True)
    X = X * isc
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-6)
    Xc = X.reshape(-1, C, L).transpose(0, 1).contiguous(); P = torch.empty(C, K, L)
    for c0 in range(0, C, KM_G):
        x = Xc[c0:c0 + KM_G]; g = x.shape[0]; p = x[:, torch.randperm(x.shape[1])[:K]].clone()
        goff = (torch.arange(g) * K)[:, None]; xf = x.reshape(-1, L)
        for _ in range(KM_IT):
            a = torch.baddbmm((p * p).sum(-1)[:, None, :], x, p.transpose(1, 2), alpha=-2).argmin(-1)   # g, n
            flat = (a + goff).reshape(-1)
            sums = torch.zeros(g * K, L).index_add_(0, flat, xf)
            cnt = torch.bincount(flat, minlength=g * K).float()[:, None]
            p = torch.where(cnt > 0, sums / cnt.clamp(min=1), p.reshape(-1, L)).view(g, K, L)
        P[c0:c0 + KM_G] = p
    del X, Xc
    P = P.half().float()  # the evaluator encodes with fp16 prototypes
    PP = (P * P).sum(-1)[:, None, :]
    def encode(x):  # x: n,DT -> n,C local codes (same scaled space as the evaluator)
        x = (x.float() * isc).reshape(-1, C, L).transpose(0, 1)
        return torch.baddbmm(PP, x, P.transpose(1, 2), alpha=-2).argmin(-1).transpose(0, 1).to(torch.uint8)
    cf = torch.cat([encode(h) for h in Ht.reshape(-1, DT).split(2048)])     # S*T, C
    off = torch.arange(C) * K
    Z = ((P - mu.view(C, 1, L)) / sd.view(C, 1, L)).reshape(C * K, L)      # standardized decoded prototypes
    def zhat(codes): return F.embedding(codes.long() + off, Z).reshape(-1, DT)
    print(f"kmeans+encode {time.time() - t0:.0f}s", flush=True)

    tr, ho = slice(0, S - NH), slice(S - NH, S)
    hdf = Hd.reshape(-1, DD); tpf, tif = TP.reshape(-1, TP.shape[-1]), TI.reshape(-1, TI.shape[-1])
    def batch(sl, lag, idx=None):  # idx: flat positions within slice sl
        base = sl.start * Tn; n = (sl.stop - sl.start) * Tn
        idx = torch.arange(n) if idx is None else idx
        g = base + idx; m = (g % Tn) >= lag; src = torch.where(m, g - lag, g)
        return cf[src], m, hdf[g].float(), tpf[g].float(), tif[g]

    def soft_alpha(h, tp, ti, tau=1.0):  # alpha on {target top-k, rest}
        lq = F.log_softmax(h @ EV.T / tau, -1); qt = lq.gather(1, ti).exp()
        qr = (1 - qt.sum(-1)).clamp(min=0); pr = (1 - tp.sum(-1)).clamp(min=0)
        return (torch.minimum(tp, qt).sum(-1) + torch.minimum(pr, qr)).mean()

    def soft_terms(h, tp, ti):  # (alpha~, CE of the 33-bucket target under q) for the training loss
        lq = F.log_softmax(h @ EV.T, -1); lqt = lq.gather(1, ti); qt = lqt.exp()
        qr = (1 - qt.sum(-1)).clamp(min=1e-6); pr = (1 - tp.sum(-1)).clamp(min=0)
        a = (torch.minimum(tp, qt).sum(-1) + torch.minimum(pr, qr)).mean()
        ce = (-(tp * lqt).sum(-1) - pr * qr.log()).mean()
        return a, ce

    HO = {l: batch(ho, l) for l in lags}
    TR16 = {l: batch(TRM, l) for l in lags}   # in-sample monitor (no dropout) for the generalization gap
    @torch.no_grad()
    def holdout(delta_fn, lag, tau=1.0, D=None):
        c, m, hd, tp, ti = (HO if D is None else D)[lag]; acc = 0.0
        for i in range(0, hd.shape[0], 1024):
            h = hd[i:i+1024] + delta_fn(c[i:i+1024]) * m[i:i+1024, None]
            acc += soft_alpha(h, tp[i:i+1024], ti[i:i+1024], tau).item() * h.shape[0]
        return acc / hd.shape[0]

    W = torch.zeros(DT, DD, requires_grad=True); b = torch.zeros(DD, requires_grad=True)
    A = torch.zeros(C * K, RE, requires_grad=True)                                   # per-cell embedding (init 0)
    U = torch.linalg.qr(torch.randn(DD, RE))[0].T.contiguous().requires_grad_(True)  # orthonormal 64x1024 projection
    G = torch.ones(len(lags), requires_grad=True)   # per-lag gain, trained jointly (forward: h = Hd + gain[lag] * delta)
    opt = torch.optim.Adam([{"params": [W, b, A, U]}, {"params": [G], "lr": GLR}], lr=LR)
    def lin(Wt, bt, At, Ut, g=1.0, emb=True):
        def f(c):
            d = zhat(c) @ Wt + bt
            return (d + F.embedding_bag(c.long() + off, At, mode="sum") @ Ut if emb else d) * g
        return f
    cur = lambda: (W.detach(), b.detach(), A.detach(), U.detach())
    N = (S - NH) * Tn; best, bad = (-1.0, *[t.clone() for t in cur()], G.detach().clone()), 0; stop = False
    print(f"holdout start {sum(holdout(lin(*cur()), l) for l in lags) / len(lags):.4f} "
          f"train16 {sum(holdout(lin(*cur()), l, D=TR16) for l in lags) / len(lags):.4f} drop {DROP} adrop {ADROP} klw {KLW}", flush=True)
    # cosine LR decay to ~0 over the available training time (or the step budget, whichever ends first)
    t_tr = time.time() - t0; T_end = ctx["time_limit_s"] - 240; total = EPOCHS * ((N + B - 1) // B); step = 0
    run = [0.0, 0.0, 0, 0.0]   # running lag-1 train alpha~, CE, count, current lam
    def evaluate(tag):
        nonlocal best, bad
        Gd = G.detach().clone()
        hl = [holdout(lin(*cur(), Gd[j].item()), l) for j, l in enumerate(lags)]; ha = sum(hl) / len(hl)
        n1 = max(run[2], 1)
        print(f"ep {tag} holdout alpha~ {ha:.4f} lags {[round(v, 4) for v in hl]} gain {[round(v, 3) for v in Gd.tolist()]} "
              f"|A| {A.detach().norm():.2f} lag1 train a {run[0] / n1:.4f} ce {run[1] / n1:.3f} lam {run[3]:.3f} "
              f"lr {opt.param_groups[0]['lr']:.2e} t {time.time() - t0:.0f}s", flush=True)
        run[0] = run[1] = 0.0; run[2] = 0
        if ha > best[0]: best, bad = (ha, *[t.clone() for t in cur()], Gd), 0
        else: bad += 1
    for ep in range(EPOCHS):
        perm = torch.randperm(N)
        for k, i in enumerate(range(0, N, B)):
            frac = min(1.0, max((time.time() - t0 - t_tr) / max(T_end - t_tr, 1.0), step / total))
            sc = max(0.5 * (1 + math.cos(math.pi * frac)), 0.01)
            for g, base in zip(opt.param_groups, (LR, GLR)): g["lr"] = base * sc
            li = torch.randint(len(lags), ()).item(); lag = lags[li]
            c, m, hd, tp, ti = batch(tr, lag, perm[i:i + B])
            pa = ADROP[li]; keep = (torch.rand(c.shape) >= pa).float() / (1 - pa)   # embedding's own chunk-dropout rate
            e = F.embedding_bag(c.long() + off, A, mode="sum", per_sample_weights=keep) @ U
            h = hd + G[li] * (F.dropout(zhat(c), DROP[li], True) @ W + b + e) * m[:, None]   # lag-dependent rate
            lam = KLW[li] * max(0.0, 1.0 - frac / KL_END)   # lag-dependent KL->alpha curriculum
            if KLW[li] > 0:
                a, ce = soft_terms(h, tp, ti); loss = -a + lam * ce
                run[0] += a.item(); run[1] += ce.item(); run[2] += 1; run[3] = lam
            else:
                loss = -soft_alpha(h, tp, ti)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if time.time() - t0 > T_end or step >= total: stop = True; break
            if (k + 1) % (N // B // 4) == 0:
                evaluate(f"{ep}.{k}")
                if bad >= 12: stop = True; break
        if stop: break
    evaluate("final")   # the lowest-LR weights
    _, Wb, bb, Ab, Ub, Gb = best
    gains = [round(float(v), 4) for v in Gb]
    t16 = [holdout(lin(Wb, bb, Ab, Ub, g), l, D=TR16) for g, l in zip(gains, lags)]
    noemb = [holdout(lin(Wb, bb, Ab, Ub, g, emb=False), l) for g, l in zip(gains, lags)]
    with torch.no_grad():
        cs = HO[lags[0]][0][:2048]; dl = zhat(cs) @ Wb; de = F.embedding_bag(cs.long() + off, Ab, mode="sum") @ Ub
    print(f"best: train16 {sum(t16) / len(t16):.4f} lags {[round(v, 4) for v in t16]} holdout {best[0]:.4f} "
          f"gap {sum(t16) / len(t16) - best[0]:.4f} |W| {Wb.norm():.2f} |b| {bb.norm():.2f} |A| {Ab.norm():.2f} "
          f"|emb|/|lin| {de.norm() / dl.norm():.3f} holdout w/o emb {sum(noemb) / len(noemb):.4f} lags {[round(v, 4) for v in noemb]}", flush=True)
    with torch.no_grad():
        T = torch.einsum("ckl,cld->ckd", Z.view(C, K, L), Wb.view(C, L, DD)) + bb / C   # exact table export
        T += (Ab @ Ub).view(C, K, DD)   # per-cell embedding, exact
        Tq = q8(T).reshape(C * K, DD)
    tabg = lambda g: (lambda c: F.embedding_bag(c.long() + off, Tq, mode="sum") * g)
    print(f"holdout fp {best[0]:.4f} int8 {sum(holdout(tabg(g), l) for g, l in zip(gains, lags)) / len(lags):.4f} gain {gains}", flush=True)
    taus = [max([0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2], key=lambda t: holdout(tabg(g), l, t)) for g, l in zip(gains, lags)]
    print("tau", taus, f"t {time.time() - t0:.0f}s", flush=True)
    return {"P": P, "T": T, "bits": 8, "in_scale": isc, "tau": taus, "gain": gains}
