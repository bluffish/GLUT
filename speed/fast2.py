"""ctypes wrappers around kernels2.c (inference only): the integer lookup projection and the
product-quantized output head. Build: speed/build.sh."""
import ctypes, hashlib, os, sys, torch, torch.nn as nn

_d = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_d))
_lib2 = ctypes.CDLL(os.path.join(_d, "libk2.so"))
vp, ci = ctypes.c_void_p, ctypes.c_int
_lib2.huge_alloc.restype = vp
_lib2.huge_alloc.argtypes = [ctypes.c_size_t]
_lib2.huge_free.restype = None
_lib2.huge_free.argtypes = [vp]
_lib2.lut2_fwd.restype = None
_lib2.lut2_fwd.argtypes = [vp, ci, ci, ci, ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci]
_lib2.lut2f_fwd.restype = None
_lib2.lut2f_fwd.argtypes = [vp, ci, ci, ci, ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci]
_lib2.pqhead_fwd.restype = ci
_lib2.pqhead_fwd.argtypes = [vp, ci, ci, ci, ci, vp, vp, vp, vp, ci, vp, vp, vp, vp]
_lib2.pqhead_lut.argtypes = [vp, ci, ci, vp, vp, vp]
_lib2.pqhead_scan.argtypes = [vp, ci, ci, vp, vp]
_lib2.set_threads2(int(os.environ.get("THREADS", "8")))


def _huge(t):
    """Copy a tensor's bytes into 2 MB-aligned memory with huge pages requested; returns the address."""
    n = t.numel() * t.element_size()
    p = _lib2.huge_alloc(n)
    ctypes.memmove(p, t.data_ptr(), n)
    return p


class _Enc:
    """Codes of the last input, shared by projections that have the same prototypes (q/k/v, gate/up)."""
    __slots__ = ("x", "codes")

    def __init__(self):
        self.x = self.codes = None


_ENC = {}


def reset_shared():
    for e in _ENC.values():
        e.x = e.codes = None


class FastLUT2(nn.Module):
    """lib.LUTLinear on kernels2.c.
    mode="float": lut2f_fwd, any table steps (the format drafter.py writes).
    mode="int":   lut2_fwd, integer accumulation; the tables must be in the pow2 format (xlib.requant)."""

    def __init__(self, mod, pf=8, share=True, huge=True, mode="float"):
        super().__init__()
        assert mod.in_scale is None and not mod.had and mod.bits == 8
        self.C, self.K, self.L, self.m, self.mode = mod.C, mod.K, mod.L, mod.m, mode
        P = mod.P.float()
        self.Pt = (-2 * P).permute(0, 2, 1).contiguous()
        self.Pn = (P * P).sum(-1).contiguous()
        self.bias = None if mod.bias is None else mod.bias.float().contiguous()
        self.owned = huge
        if huge:
            self.tq = _huge(mod.Tq.contiguous())
        else:
            self.Tq = mod.Tq.contiguous()
            self.tq = self.Tq.data_ptr()
        pb = None if self.bias is None else self.bias.data_ptr()
        if mode == "int":
            s = mod.s.double()
            e = torch.log2(s.max() / s)
            er = e.round()
            assert (e - er).abs().max().item() < 1e-3 and er.max().item() <= 12, "tables are not in the pow2 format"
            emax = int(er.max().item())
            self.sh = (emax - er).to(torch.int32).contiguous()
            self.ord = torch.argsort(self.sh, stable=True).to(torch.int32).contiguous()
            self.scale = (mod.r.double() * s.max() * 2.0 ** (-emax)).float().contiguous()
            self.ptrs = (self.Pt.data_ptr(), self.Pn.data_ptr(), self.tq, self.ord.data_ptr(), self.sh.data_ptr(),
                         self.scale.data_ptr(), pb)
            self.fn = _lib2.lut2_fwd
        else:
            self.s, self.r = mod.s.float().contiguous(), mod.r.float().contiguous()
            self.ptrs = (self.Pt.data_ptr(), self.Pn.data_ptr(), self.tq, self.s.data_ptr(), self.r.data_ptr(), pb)
            self.fn = _lib2.lut2f_fwd
        self.enc = _ENC.setdefault(hashlib.sha1(P.contiguous().numpy().tobytes()).hexdigest(), _Enc()) if share else _Enc()
        self.pf = pf
        self.codes1 = torch.empty(1, self.C, dtype=torch.int32)

    def __del__(self):
        try:
            if getattr(self, "owned", False) and getattr(self, "tq", None) and _lib2 is not None:
                _lib2.huge_free(self.tq)
                self.tq = None
        except Exception:      # interpreter shutdown: torch's module machinery may already be gone
            pass

    def forward(self, x):
        sh = x.shape
        xf = x.reshape(-1, sh[-1])
        if xf.dtype != torch.float32:
            xf = xf.float()
        if not xf.is_contiguous():
            xf = xf.contiguous()
        N = xf.shape[0]
        if N > 16:
            return torch.cat([self.forward(c) for c in xf.split(16)]).reshape(*sh[:-1], self.m).to(x.dtype)
        enc = self.enc
        if enc.x is x and enc.codes.shape[0] == N:
            codes, do = enc.codes, 0
        else:
            codes, do = (self.codes1 if N == 1 else torch.empty(N, self.C, dtype=torch.int32)), 1
        y = torch.empty(N, self.m)
        self.fn(xf.data_ptr(), N, self.C, self.K, self.L, self.m, *self.ptrs, y.data_ptr(), codes.data_ptr(), do, self.pf)
        if do:
            enc.x, enc.codes = x, codes
        return y.reshape(*sh[:-1], self.m).to(x.dtype)


class FastPQHead(nn.Module):
    """Lookup output head (vocab/pq.py). forward(x [..., d]) -> logits [..., V] that are exact on the
    shortlist and -inf elsewhere, so softmax gives the distribution the drafter samples from."""

    def __init__(self, head, W, k=64):
        super().__init__()
        from vocab.pq import pack_codes
        self.V, self.d = W.shape
        self.P = head["P"].float().contiguous()
        self.C, _, self.L = self.P.shape
        assert self.P.shape[1] == 16 and self.C * self.L == self.d and tuple(head["codes"].shape) == (self.V, self.C)
        self.scale = None if head.get("scale") is None else head["scale"].float().contiguous()
        self.codes = _huge(pack_codes(head["codes"]))
        self.W = W.to(torch.bfloat16).contiguous().view(torch.int16)
        self.k = k
        self.score = torch.empty((self.V + 31) // 32 * 32, dtype=torch.int16)   # uint16 scores
        self.lut8 = torch.empty(self.C * 16, dtype=torch.uint8)

    def shortlist(self, h):
        """h: contiguous float32 [d]. Returns token ids [k] (int32) and their exact logits [k]."""
        idx, lg = torch.empty(self.k, dtype=torch.int32), torch.empty(self.k)
        n = _lib2.pqhead_fwd(h.data_ptr(), self.V, self.d, self.C, self.L, self.P.data_ptr(),
                             None if self.scale is None else self.scale.data_ptr(), self.codes, self.W.data_ptr(),
                             self.k, idx.data_ptr(), lg.data_ptr(), self.score.data_ptr(), self.lut8.data_ptr())
        return idx[:n], lg[:n]

    def forward(self, x):
        sh = x.shape
        xf = x.reshape(-1, sh[-1]).float().contiguous()
        out = torch.full((xf.shape[0], self.V), float("-inf"))
        for n in range(xf.shape[0]):
            idx, lg = self.shortlist(xf[n])
            out[n, idx.long()] = lg
        return out.reshape(*sh[:-1], self.V).to(x.dtype)


# ---------------------------------------------------------------- whole-pass drivers (benchmarks)
class _Lut2Job(ctypes.Structure):
    _fields_ = [(k, vp) for k in ("x", "y", "codes", "Pt", "Pn", "Tq", "ord", "sh", "scale", "bias")] + \
               [(k, ci) for k in ("N", "C", "K", "L", "m", "encode", "pf")]


class _Lut2fJob(ctypes.Structure):
    _fields_ = [(k, vp) for k in ("x", "y", "codes", "Pt", "Pn", "Tq", "s", "r", "bias")] + \
               [(k, ci) for k in ("N", "C", "K", "L", "m", "encode", "pf")]


class _LutJob(ctypes.Structure):
    _fields_ = [(k, vp) for k in ("x", "y", "codes", "P", "Pn", "Tq", "s", "r", "bias")] + [(k, ci) for k in ("N", "C", "K", "L", "m")]


class _Bf16Job(ctypes.Structure):
    _fields_ = [(k, vp) for k in ("x", "y", "W")] + [(k, ci) for k in ("N", "d", "m")]


class _QkJob(ctypes.Structure):
    _fields_ = [(k, vp) for k in ("x", "y", "Q", "S", "Z")] + [(k, ci) for k in ("N", "d", "m", "bits", "g")]


def make_pass(mods, xs, N, share=True):
    """A C job list that calls every module in `mods` once on xs[input dim] ([N, d] float32), and the
    buffers it writes into. Returns (run, keep): run() executes the pass inside C."""
    import fast
    keep, jobs = [], []
    first = mods[0]
    last_enc = {}
    for mdl in mods:
        d = getattr(mdl, "d", None) or mdl.C * mdl.L
        x = xs[d]
        y = torch.empty(N, mdl.m)
        keep.append(y)
        if isinstance(mdl, FastLUT2):
            key = id(mdl.enc)
            if share and key in last_enc and last_enc[key][0] is x:
                codes, enc = last_enc[key][1], 0
            else:
                codes, enc = torch.empty(N, mdl.C, dtype=torch.int32), 1
                last_enc[key] = (x, codes)
            keep.append(codes)
            J = _Lut2Job if mdl.mode == "int" else _Lut2fJob
            jobs.append(J(x.data_ptr(), y.data_ptr(), codes.data_ptr(), *mdl.ptrs, N, mdl.C, mdl.K, mdl.L, mdl.m, enc, mdl.pf))
        elif isinstance(mdl, fast.FastLUT):
            codes = torch.empty(N, mdl.C, dtype=torch.int32)
            keep.append(codes)
            jobs.append(_LutJob(x.data_ptr(), y.data_ptr(), codes.data_ptr(), mdl.P.data_ptr(), mdl.Pn.data_ptr(), mdl.Tq.data_ptr(),
                                mdl.s.data_ptr(), mdl.r.data_ptr(), None if mdl.bias is None else mdl.bias.data_ptr(),
                                N, mdl.C, mdl.K, mdl.L, mdl.m))
        elif isinstance(mdl, fast.FastBF16):
            jobs.append(_Bf16Job(x.data_ptr(), y.data_ptr(), mdl.W.data_ptr(), N, mdl.d, mdl.m))
        elif isinstance(mdl, fast.FastQ):
            jobs.append(_QkJob(x.data_ptr(), y.data_ptr(), mdl.Q.data_ptr(), mdl.S.data_ptr(), mdl.Z.data_ptr(), N, mdl.d, mdl.m, mdl.bits, mdl.g))
        else:
            raise TypeError(type(mdl))
    T = type(jobs[0])
    arr = (T * len(jobs))(*jobs)
    fn = {_Lut2Job: _lib2.lut2_many, _Lut2fJob: _lib2.lut2f_many, _LutJob: _lib2.lut_many, _Bf16Job: _lib2.bf16_many, _QkJob: _lib2.qk_many}[T]
    n = len(jobs)
    keep.append(arr)
    return (lambda: fn(arr, n)), keep
