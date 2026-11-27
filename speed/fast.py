"""ctypes wrappers around kernels.c as drop-in nn.Modules (inference only)."""
import ctypes, os, math, torch, torch.nn as nn

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libk.so"))
_p = lambda t: ctypes.c_void_p(t.data_ptr())
_i = ctypes.c_int
_lib.set_threads(_i(int(os.environ.get("THREADS", "8"))))


class FastLUT(nn.Module):
    """Same math as lib.LUTLinear (no in_scale / Hadamard; asserted)."""
    def __init__(self, mod):
        super().__init__()
        assert mod.in_scale is None and not mod.had and mod.bits == 8
        self.C, self.K, self.L, self.m = mod.C, mod.K, mod.L, mod.m
        self.P = mod.P.float().contiguous()
        self.Pn = (self.P * self.P).sum(-1).contiguous()
        self.Tq = mod.Tq.contiguous()
        self.s = mod.s.float().contiguous(); self.r = mod.r.float().contiguous()
        self.bias = None if mod.bias is None else mod.bias.float().contiguous()

    def forward(self, x):
        sh = x.shape
        xf = x.reshape(-1, sh[-1]).float().contiguous()
        N = xf.shape[0]
        if N > 16:
            return torch.cat([self.forward(c) for c in xf.split(16)]).reshape(*sh[:-1], self.m).to(x.dtype)
        y = torch.empty(N, self.m)
        codes = torch.empty(N, self.C, dtype=torch.int32)
        _lib.lut_fwd(_p(xf), _i(N), _i(self.C), _i(self.K), _i(self.L), _i(self.m), _p(self.P), _p(self.Pn),
                     _p(self.Tq), _p(self.s), _p(self.r), None if self.bias is None else _p(self.bias), _p(y), _p(codes))
        return y.reshape(*sh[:-1], self.m).to(x.dtype)


class FastBF16(nn.Module):
    def __init__(self, W, bias=None):
        super().__init__()
        self.m, self.d = W.shape
        self.W = W.to(torch.bfloat16).contiguous().view(torch.int16)
        self.bias = None if bias is None else bias.float()

    def forward(self, x):
        sh = x.shape
        xf = x.reshape(-1, sh[-1]).float().contiguous()
        N = xf.shape[0]
        if N > 16:
            return torch.cat([self.forward(c) for c in xf.split(16)]).reshape(*sh[:-1], self.m).to(x.dtype)
        if N > 1:                                   # verification batches: oneDNN bf16 GEMM
            y = torch.nn.functional.linear(xf.to(torch.bfloat16), self.W.view(torch.bfloat16)).float()
            if self.bias is not None: y += self.bias
            return y.reshape(*sh[:-1], self.m).to(x.dtype)
        y = torch.empty(N, self.m)
        _lib.bf16_fwd(_p(xf), _i(N), _i(self.d), _i(self.m), _p(self.W), _p(y))
        if self.bias is not None:
            y += self.bias
        return y.reshape(*sh[:-1], self.m).to(x.dtype)


def pack(q, bits, g):
    """q [m, d] ints in [0, 2^bits) -> planar-packed uint8 [m, d*bits/8]."""
    m, d = q.shape
    per, gb = 8 // bits, g * bits // 8
    q = q.to(torch.uint8).reshape(m, d // g, per, gb)
    out = torch.zeros(m, d // g, gb, dtype=torch.uint8)
    for k in range(per):
        out |= q[:, :, k, :] << (k * bits)
    return out.reshape(m, -1).contiguous()


class FastQ(nn.Module):
    """k-bit asymmetric group quantization (RTN/GPTQ format): w = s * (q - z)."""
    def __init__(self, W, bits, g, q=None, s=None, z=None):
        super().__init__()
        self.m, self.d = W.shape
        self.bits, self.g = bits, g
        if q is None:                      # RTN from W
            Wg = W.float().reshape(self.m, -1, g)
            mn, mx = Wg.amin(-1), Wg.amax(-1)
            qmax = 2 ** bits - 1
            s = ((mx - mn) / qmax).clamp(min=1e-8); z = (-mn / s).round()
            q = (Wg / s[..., None] + z[..., None]).round().clamp(0, qmax).reshape(self.m, self.d)
        self.Q = pack(q, bits, g)
        self.S = s.half().contiguous().view(torch.int16); self.Z = z.half().contiguous().view(torch.int16)

    def forward(self, x):
        sh = x.shape
        xf = x.reshape(-1, sh[-1]).float().contiguous()
        N = xf.shape[0]
        if N > 16:
            return torch.cat([self.forward(c) for c in xf.split(16)]).reshape(*sh[:-1], self.m).to(x.dtype)
        y = torch.empty(N, self.m)
        _lib.qk_fwd(_p(xf), _i(N), _i(self.d), _i(self.m), _i(self.bits), _i(self.g),
                    _p(self.Q), _p(self.S), _p(self.Z), _p(y))
        return y.reshape(*sh[:-1], self.m).to(x.dtype)

    def dequant(self):
        per, gb = 8 // self.bits, self.g * self.bits // 8
        Qb = self.Q.reshape(self.m, -1, gb)
        q = torch.stack([(Qb >> (k * self.bits)) & (2 ** self.bits - 1) for k in range(per)], 2).reshape(self.m, self.d).float()
        s = self.S.view(torch.float16).float().repeat_interleave(self.g, 1)
        z = self.Z.view(torch.float16).float().repeat_interleave(self.g, 1)
        return s * (q - z)
