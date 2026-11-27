"""EAGLE-3 / SD^2-style target-feature injection into the LUT drafter, trained jointly.

Feature  : f_t = [low; mid; high] residual stream of the 1.7B target (layers 2, 14, 25), each
           RMS-normalized, then per-dim standardized (6144-d)  -- EAGLE-3 multi-layer fusion.
Encoding : PQ codes of f_t (C = 6144/L chunks, K prototypes), fixed before training. The injection
           is trained as a dense map on the PQ reconstruction f^_t, so it converts EXACTLY to a
           lookup table T[c,k] = M_c p_{c,k} (lookup-only at run time).
Injection: v_l = gain_l[lag] * (U_l g) + b_l[lag],  g = W_f f^  (fusion FC, 6144 -> 1024),
           added to the residual stream entering drafter layer l for l in POINTS.
           POINTS = (0,) is EAGLE-3's input fusion (embedding + fused feature); extra points follow
           SD^2 / DFlash (inject deeper so the signal does not dilute with depth).
Timing   : draft blocks of 4. A position drafted as the k-th token of a block sees target features
           only up to position (block start - 1) = t - k ("lag k"); the whole block shares that one
           feature (one lookup per block). Training uses a random block offset per batch, so every
           position sees every lag (training-time-test-lite; cf. SD^2's random delta).
Joint    : drafter trained together with the injection (#4): all RMSNorm gains and a rank-r
           additive correction of every LUT table, dT[c,k,:] = A[c*K+k] @ B, merged exactly into
           the int8 tables afterwards. Gradients through the LUT encoders use a straight-through
           estimator with the original dense weight (dy/dx := W).
"""
import os, sys, math, time, torch, torch.nn as nn, torch.nn.functional as F
R = os.environ.get("GLUT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R)
import lib
CACHE = f"{R}/feat/cache"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DD, DT, NL = 1024, 2048, 28


# ---------------------------------------------------------------- LUT layer with STE + table-LoRA
class _STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, Wq, r, bias, Wd):
        ctx.Wd = Wd
        y = F.embedding_bag(idx, Wq, mode="sum") * r
        return y if bias is None else y + bias

    @staticmethod
    def backward(ctx, gy):
        return gy @ ctx.Wd.float(), None, None, None, None, None


class LUTTrain(nn.Module):
    def __init__(self, P, Tq, s, r, bias, Wd, rank):
        super().__init__()
        C, K, L = P.shape
        self.C, self.K, self.L, self.m = C, K, L, Tq.shape[2]
        self.register_buffer("P", P.float().contiguous())
        self.register_buffer("Pn", (self.P * self.P).sum(-1)[:, None, :])
        self.register_buffer("Tq", Tq)
        self.register_buffer("s", s.float()); self.register_buffer("r", r.float())
        self.register_buffer("bias", None if bias is None else bias.float())
        self.register_buffer("Wd", Wd.to(torch.bfloat16))        # dense weight, backward only
        self.register_buffer("off", torch.arange(C) * K)
        self.rank = rank
        if rank:
            self.A = nn.Parameter(torch.zeros(C * K, rank))
            self.B = nn.Parameter(torch.randn(rank, self.m) * (0.02 / math.sqrt(rank)))

    def codes(self, x):
        xs = x.reshape(-1, self.C, self.L).transpose(0, 1)
        d = -2 * xs @ self.P.transpose(1, 2) + self.Pn
        return d.argmin(-1).transpose(0, 1) + self.off

    def table(self):
        return (self.Tq.float() * self.s[:, None, None]).reshape(self.C * self.K, self.m)

    def forward(self, x):
        sh = x.shape
        xf = x.reshape(-1, sh[-1]).float()
        with torch.no_grad():
            idx = self.codes(xf)
        y = _STE.apply(xf, idx, self.table(), self.r, self.bias, self.Wd)
        if self.rank:
            y = y + F.embedding_bag(idx, self.A, mode="sum") @ self.B
        return y.reshape(*sh[:-1], self.m)

    @torch.no_grad()
    def merged(self):
        """Return lib.LUTLinear spec with the LoRA correction merged into requantized int8 tables."""
        T = (self.Tq.float() * self.s[:, None, None]) * self.r
        if self.rank:
            T = T + (self.A @ self.B).reshape(self.C, self.K, self.m)
        return T


def load_drafter(rank=0, lut_path=f"{R}/speed/lut_drafter.pt"):
    d = lib.load_draft(torch.float32)
    ck = torch.load(lut_path, mmap=True)
    st, meta = ck["state"], ck["meta"]
    for n, mt in meta.items():
        assert mt["had"] == 0 and st.get(f"{n}.in_scale") is None
        p, a = n.rsplit(".", 1); par = d.get_submodule(p)
        Wd = getattr(par, a).weight.data
        mod = LUTTrain(st[f"{n}.P"], st[f"{n}.Tq"].clone(), st[f"{n}.s"], st[f"{n}.r"], st.get(f"{n}.bias"), Wd, rank)
        setattr(par, a, mod)
    d.load_state_dict({k: v for k, v in st.items() if "norm" in k}, strict=False)
    del ck, st
    for p in d.parameters():
        p.requires_grad_(False)
    return d


# ---------------------------------------------------------------- features
def load_feats(split):
    return torch.load(f"{CACHE}/{split}_ml.pt", mmap=True)          # S,256,3,2048 fp16


def norm_feats(H, mu=None, sd=None):
    x = H.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)     # per-layer RMS norm
    x = x.reshape(*x.shape[:-2], 3 * DT)
    if mu is not None:
        x = (x - mu) / sd
    return x


class PQ:
    def __init__(self, P):
        P = P.to(DEV); self.P = P; self.C, self.K, self.L = P.shape
        self.Pn = (P * P).sum(-1)[:, None, :]; self.off = torch.arange(self.C, device=DEV) * self.K

    @torch.no_grad()
    def encode(self, x):                                            # N,D -> N,C (flat ids)
        out = []
        x = x.to(DEV)
        for xb in x.split(4096):
            xs = xb.reshape(-1, self.C, self.L).transpose(0, 1)
            out.append((-2 * xs @ self.P.transpose(1, 2) + self.Pn).argmin(-1).transpose(0, 1))
        return (torch.cat(out) + self.off).int().cpu()

    def decode(self, idx):                                           # N,C -> N,D
        return self.P.reshape(-1, self.L)[idx.to(DEV).long()].reshape(idx.shape[0], -1)


@torch.no_grad()
def fit_pq(x, L, K, iters=25, seed=0):
    g = torch.Generator().manual_seed(seed)
    N, D = x.shape; C = D // L
    xs = x.reshape(N, C, L).transpose(0, 1).contiguous()            # C,N,L
    P = xs[:, torch.randperm(N, generator=g)[:K]].clone()
    for _ in range(iters):
        a = (-2 * xs @ P.transpose(1, 2) + (P * P).sum(-1)[:, None, :]).argmin(-1)   # C,N
        S = torch.zeros(C, K, L, device=x.device).scatter_add_(1, a[..., None].expand(-1, -1, L), xs)
        n = torch.zeros(C, K, device=x.device).scatter_add_(1, a, torch.ones_like(a, dtype=torch.float))
        empty = n == 0
        P = torch.where(empty[..., None], P, S / n.clamp(min=1)[..., None])
        if empty.any():                                               # reseed empty cells
            ci, ki = empty.nonzero(as_tuple=True)
            P[ci, ki] = xs[ci, torch.randint(N, (len(ci),), generator=g)]
    return P


# ---------------------------------------------------------------- injection
class Inject(nn.Module):
    def __init__(self, points, dg=1024):
        super().__init__()
        self.points = tuple(points)
        self.Wf = nn.Linear(3 * DT, dg, bias=False)
        nn.init.normal_(self.Wf.weight, std=1 / math.sqrt(3 * DT))
        self.U = nn.Parameter(torch.zeros(len(points), DD, dg))        # zero init: starts at the base LUT drafter
        self.gain = nn.Parameter(torch.ones(len(points), 4))
        self.b = nn.Parameter(torch.zeros(len(points), 4, DD))

    def forward(self, fh, lag):
        """fh: B,T,6144 PQ-reconstructed feature already shifted by lag; lag: B,T in 1..4 (0 = none)."""
        g = self.Wf(fh)                                               # B,T,dg
        v = torch.einsum("btg,pdg->pbtd", g, self.U)                  # P,B,T,1024
        li = (lag - 1).clamp(min=0)
        v = v * self.gain[:, li][..., None] + self.b[:, li]
        return v * (lag > 0)[None, ..., None].float()

    @torch.no_grad()
    def tables(self, pq):
        """Exact lookup form: T[c,k,(point,1024)] = (U_p Wf)_c p_{c,k}."""
        M = torch.einsum("pdg,gx->pdx", self.U, self.Wf.weight)       # P,1024,6144
        Pc = pq.P                                                      # C,K,L
        Mc = M.reshape(len(self.points), DD, pq.C, pq.L)
        return torch.einsum("pdcl,ckl->ckpd", Mc, Pc).reshape(pq.C, pq.K, -1)


class Hooks:
    """Add the current injection to the residual stream entering the chosen decoder layers."""
    def __init__(self, model, points):
        self.v = None; self.h = []
        for i, l in enumerate(points):
            layer = model.model.layers[l]
            self.h.append(layer.register_forward_pre_hook(self._mk(i), with_kwargs=True))

    def _mk(self, i):
        def hook(mod, args, kwargs):
            if self.v is None:
                return None
            if args:
                return (args[0] + self.v[i].to(args[0].dtype),) + args[1:], kwargs
            kwargs = dict(kwargs); kwargs["hidden_states"] = kwargs["hidden_states"] + self.v[i]
            return args, kwargs
        return hook


def lag_layout(T, offset):
    """k-th drafted token of its block (1..4) for block starts at positions = offset mod 4."""
    s = torch.arange(T)
    return ((s - offset) % 4) + 1


def shifted(idx, lag):
    """idx: B,T,C feature codes; lag: T -> codes at t-lag (and validity)."""
    T = idx.shape[1]
    src = torch.arange(T) - lag
    ok = src >= 0
    return idx[:, src.clamp(min=0)], ok


# ---------------------------------------------------------------- dense drafter (exact gradients)
class LoRALinear(nn.Module):
    """Frozen dense W plus a trainable low-rank correction (B zero-init). merged() = W + s B A."""
    def __init__(self, lin, rank, alpha=16.0):
        super().__init__()
        self.weight = lin.weight; self.bias = lin.bias
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.rank, self.s = rank, alpha / max(rank, 1)
        if rank:
            self.A = nn.Parameter(torch.randn(rank, lin.in_features) / math.sqrt(lin.in_features))
            self.B = nn.Parameter(torch.zeros(lin.out_features, rank))

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        if self.rank:
            y = y + self.s * F.linear(F.linear(x, self.A), self.B)
        return y

    @torch.no_grad()
    def merged(self):
        W = self.weight.data.float()
        return W + self.s * self.B.float() @ self.A.float() if self.rank else W


def load_dense(rank=0):
    """Original fp32 Qwen3-0.6B (original norms; the LUT build re-picks the output temperature)."""
    d = lib.load_draft(torch.float32)
    for p in d.parameters():
        p.requires_grad_(False)
    if rank:
        for n, m in list(lib.projections(d).items()):
            p, a = n.rsplit(".", 1); setattr(d.get_submodule(p), a, LoRALinear(m, rank))
    return d


def merge_dense(d):
    """Replace LoRALinear modules by plain nn.Linear with merged weights (in place)."""
    for n, m in list(d.named_modules()):
        if isinstance(m, LoRALinear):
            lin = nn.Linear(m.in_features, m.out_features, bias=m.bias is not None)
            lin.weight.data.copy_(m.merged())
            if m.bias is not None: lin.bias.data.copy_(m.bias.data)
            p, a = n.rsplit(".", 1); setattr(d.get_submodule(p), a, lin)
    return d
