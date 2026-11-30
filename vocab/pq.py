"""Lookup output head: product-quantized vocabulary matrix with exact rescoring of a shortlist.

The drafter's output head W [V, d] is the largest matrix a drafter reads (311 MB in fp16 for
Qwen3-0.6B, against 124 MB for all lookup projections together). Here every row of W is stored as
C = d/L codes of 4 bits (K = 16 prototypes per L-dim chunk), in a rescaled basis W' = W * scale,
h' = h / scale with scale_j = rms(h_j), so that k-means minimizes the hidden-weighted score error.

Per token:
  1. lut[c, k] = <h'_c, P[c, k]>            C*K*L multiplies (16 d), no pass over W
  2. quantize lut to uint8 (shared step)
  3. score[v] = sum_c lut8[c, code[v, c]]   V*C lookups and adds over V*C/2 bytes
  4. shortlist = top-k of score; exact logits h . W[v] for the k rows only
The drafter then samples from softmax over the shortlist. Speculative sampling is exact for any
proposal distribution, so the output distribution is unchanged; only acceptance can move.
"""
import torch

K = 16


@torch.no_grad()
def fit_pq(W, L, scale=None, iters=25, seed=0, group=64):
    """W [V, d] -> P [C, K, L] (in the scaled basis), codes [V, C] uint8."""
    V, d = W.shape
    C = d // L
    X = W if scale is None else W * scale
    g = torch.Generator(device="cpu").manual_seed(seed)
    P = torch.empty(C, K, L, device=W.device)
    codes = torch.empty(V, C, dtype=torch.uint8, device=W.device)
    for c0 in range(0, C, group):
        xs = X[:, c0 * L:(c0 + group) * L].reshape(V, -1, L).transpose(0, 1).contiguous()   # G,V,L
        G = xs.shape[0]
        p = xs[:, torch.randperm(V, generator=g)[:K].to(W.device)].clone()
        for it in range(iters + 1):
            a = ((p * p).sum(-1)[:, None, :] - 2 * xs @ p.transpose(1, 2)).argmin(-1)        # G,V
            if it == iters:
                break
            S = torch.zeros(G, K, L, device=W.device).scatter_add_(1, a[..., None].expand(-1, -1, L), xs)
            n = torch.zeros(G, K, device=W.device).scatter_add_(1, a, torch.ones(G, V, device=W.device))
            empty = n == 0
            p = torch.where(empty[..., None], p, S / n.clamp(min=1)[..., None])
            if empty.any():
                ci, ki = empty.nonzero(as_tuple=True)
                p[ci, ki] = xs[ci, torch.randint(V, (len(ci),), generator=g).to(W.device)]
        P[c0:c0 + G] = p
        codes[:, c0:c0 + G] = a.transpose(0, 1).to(torch.uint8)
    return P, codes


def decode(P, codes):
    """Reconstructed rows in the scaled basis, [V, d]."""
    C, _, L = P.shape
    idx = codes.long() + torch.arange(C, device=codes.device) * K
    return P.reshape(C * K, L)[idx].reshape(codes.shape[0], C * L)


def luts(h, P, scale=None):
    """Float per-query tables [N, C, K] for hidden states h [N, d]."""
    C, _, L = P.shape
    hs = h if scale is None else h / scale
    return torch.einsum("ncl,ckl->nck", hs.reshape(-1, C, L), P)


def quant_luts(lut):
    """uint8 tables with one step for all chunks, as the kernel builds them (speed/kernels2.c
    pqhead_lut). Sums over the C chunks fit in uint16. Returns integer-valued float [N, C, K]."""
    C = lut.shape[1]
    lo = lut.amin(-1, keepdim=True)
    rng = (lut.amax(-1, keepdim=True) - lo)
    qs = torch.minimum(255 / rng.amax(1, keepdim=True).clamp(min=1e-30),
                       (65535 - C) / rng.sum(1, keepdim=True).clamp(min=1e-30))
    return torch.floor((lut - lo) * qs + 0.5)


def onehot_codes(codes, dtype=torch.float32):
    """[C*K, V] one-hot of the codes: scores = lut.reshape(N, C*K) @ onehot."""
    V, C = codes.shape
    idx = codes.long() + torch.arange(C, device=codes.device) * K
    return torch.zeros(C * K, V, dtype=dtype, device=codes.device).scatter_(0, idx.t().contiguous(), 1.0)


def pack_codes(codes):
    """[V, C] 4-bit codes -> kernel layout uint8 [ceil(V/32), C/2, 32]: byte i of pair p in block b
    holds code(32b+i, 2p) in the low nibble and code(32b+i, 2p+1) in the high nibble."""
    V, C = codes.shape
    assert C % 2 == 0
    nb = (V + 31) // 32
    c = torch.zeros(nb * 32, C, dtype=torch.uint8)
    c[:V] = codes.cpu()
    b = (c[:, 0::2] | (c[:, 1::2] << 4)).view(nb, 32, C // 2).transpose(1, 2).contiguous()
    return b
