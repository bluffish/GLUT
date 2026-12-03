"""ctypes wrapper around decode.c: a whole Qwen3 forward step in one C call (inference only).

FusedQwen3(model, head=None, maxlen=1024) takes a Qwen3ForCausalLM whose projections are nn.Linear
(run as bf16) or lib.LUTLinear (run on kernels2.c: integer kernel if the tables are in the pow2
format, float kernel otherwise). head: None for the dense bf16 output head, or a lookup head file
(vocab/run.py) for the product-quantized head with a shortlist of k tokens.

  f.forward(tokens, all=False) -> logits [V] of the last token, or [N, V] with all=True
  with a lookup head: forward(tokens) -> (token ids [k], logits [k]) of the last token
  f.len / f.crop(n)  KV-cache length; crop drops everything after the first n positions
Build: speed/build.sh (libk3.so).
"""
import ctypes, os, sys, torch, torch.nn as nn

_d = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _d); sys.path.insert(0, os.path.dirname(_d))
import lib, fast, fast2

_lib = ctypes.CDLL(os.path.join(_d, "libk3.so"))
vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
_lib.set_threads2(int(os.environ.get("THREADS", "8")))


class _Proj(ctypes.Structure):
    _fields_ = [(k, ci) for k in ("kind", "d", "m", "C", "K", "L", "share", "pf")] + \
               [(k, vp) for k in ("W", "Pt", "Pn", "Tq", "ord", "sh", "scale", "s", "r", "bias", "codes", "Tb")]


class _Layer(ctypes.Structure):
    _fields_ = [(k, vp) for k in ("in_ln", "post_ln", "q_norm", "k_norm")] + [("p", _Proj * 7)]


class _Model(ctypes.Structure):
    _fields_ = [(k, ci) for k in ("nl", "d", "nh", "nkv", "hd", "ff", "V", "maxlen")] + [("eps", cf), ("theta", cf)] + \
               [("emb", vp), ("norm", vp), ("head", vp)] + [(k, ci) for k in ("pq", "pq_C", "pq_L", "pq_k")] + \
               [(k, vp) for k in ("pq_P", "pq_scale", "pq_codes", "layers")] + [("len", ci)] + \
               [(k, vp) for k in ("kc", "vc", "cosb", "sinb", "x", "xn", "q", "k", "v", "att", "o", "g", "u", "score", "lut8")]


_lib.dec_init.argtypes = [vp]
_lib.dec_free.argtypes = [vp]
_lib.huge_free.argtypes = [vp]
_lib.dec_set_len.argtypes = [vp, ci]
_lib.dec_forward.argtypes = [vp, vp, ci, ci, vp, vp]
_lib.dec_forward.restype = ci
_lib.dec_prof.argtypes = [vp]
_lib.dec_omp_overhead.argtypes = [ci]
_lib.dec_omp_overhead.restype = ctypes.c_double
PROF = ("lut", "bf16", "attn", "misc", "head", "total", "calls")


def prof(reset=False):
    """Per-stage seconds summed over dec_forward calls since the last reset (see decode.c)."""
    b = (ctypes.c_double * 8)()
    _lib.dec_prof(b)
    if reset:
        _lib.dec_prof_reset()
    return dict(zip(PROF, b))


def set_threads(n):
    _lib.set_threads2(int(n))

NAMES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def _bf16(t):
    return t.detach().to(torch.bfloat16).contiguous().view(torch.int16)


def _f32(t):
    return t.detach().float().contiguous()


def _pow2(mod):
    s = mod.s.double()
    e = torch.log2(s.max() / s)
    return bool((e - e.round()).abs().max() < 1e-3 and e.round().max() <= 12)


def _blocked(mod, ord):
    """Tables [C][K][m] -> 64-column blocks [m/64][C][K][64] with chunks in ord order, in huge pages."""
    T = mod.Tq.contiguous()
    C, K, m = T.shape
    Tb = T[ord.long()].view(C, K, m // 64, 64).permute(2, 0, 1, 3).contiguous()
    return fast2._huge(Tb)


# GLUT_LUTCOL=0 keeps the original lookup kernel (lut2_fwd: rows split by input chunk, then a serial merge)
LUTCOL = os.environ.get("GLUT_LUTCOL", "1") != "0"


class FusedQwen3:
    def __init__(self, model, head=None, k=1024, maxlen=1024, pf=4):
        cfg = model.config
        self.keep, self.huge = [], []
        self.V, self.d, self.k = cfg.vocab_size, cfg.hidden_size, k
        layers = (_Layer * cfg.num_hidden_layers)()
        kinds = set()
        for li, ly in enumerate(model.model.layers):
            L = layers[li]
            for f, w in (("in_ln", ly.input_layernorm.weight), ("post_ln", ly.post_attention_layernorm.weight),
                         ("q_norm", ly.self_attn.q_norm.weight), ("k_norm", ly.self_attn.k_norm.weight)):
                t = _f32(w); self.keep.append(t); setattr(L, f, t.data_ptr())
            prev = None
            for j, nm in enumerate(NAMES):
                mod = ly.get_submodule(nm)
                P = L.p[j]
                if isinstance(mod, nn.Linear):
                    assert mod.bias is None
                    W = _bf16(mod.weight); self.keep.append(W)
                    P.kind, P.d, P.m, P.W = 0, mod.in_features, mod.out_features, W.data_ptr()
                    prev = None
                else:
                    mode = "int" if _pow2(mod) else "float"
                    f = fast2.FastLUT2(mod, pf=pf, mode=mode); self.keep.append(f)
                    P.kind, P.d, P.m, P.C, P.K, P.L, P.pf = (1 if mode == "int" else 2), mod.C * mod.L, mod.m, mod.C, mod.K, mod.L, pf
                    P.share = int(prev is not None and prev.enc is f.enc and prev.mode == mode)
                    if mode == "int":
                        P.Pt, P.Pn, P.Tq, P.ord, P.sh, P.scale, P.bias = f.ptrs
                        if LUTCOL and mod.m % 64 == 0:
                            P.Tb = _blocked(mod, f.ord); self.huge.append(P.Tb)
                    else:
                        P.Pt, P.Pn, P.Tq, P.s, P.r, P.bias = f.ptrs
                    prev = f
                kinds.add(("bf16", "lut2-int", "lut2-float")[P.kind])
        self.kinds = sorted(kinds)
        M = _Model()
        M.nl, M.d, M.nh, M.nkv, M.hd = cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        M.ff, M.V, M.maxlen, M.eps = cfg.intermediate_size, cfg.vocab_size, maxlen, cfg.rms_norm_eps
        rp = getattr(cfg, "rope_parameters", None) or {}
        M.theta = float(rp.get("rope_theta", getattr(cfg, "rope_theta", 1e6)))
        emb = _bf16(model.model.embed_tokens.weight)
        hw = emb if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr() else _bf16(model.lm_head.weight)
        nrm = _f32(model.model.norm.weight)
        self.keep += [emb, hw, nrm]
        M.emb, M.head, M.norm = emb.data_ptr(), hw.data_ptr(), nrm.data_ptr()
        if head is not None:
            ph = fast2.FastPQHead(torch.load(head) if isinstance(head, str) else head, model.lm_head.weight.data, k=k)
            self.keep.append(ph)
            M.pq, M.pq_C, M.pq_L, M.pq_k = 1, ph.C, ph.L, k
            M.pq_P, M.pq_scale, M.pq_codes = ph.P.data_ptr(), None if ph.scale is None else ph.scale.data_ptr(), ph.codes
            M.head = ph.W.data_ptr()
        self.pq = head is not None
        M.layers = ctypes.cast(layers, vp)
        self.layers, self.M = layers, M
        assert _lib.dec_init(ctypes.byref(M)) == 0
        self.out = torch.empty(16 * self.V if not self.pq else k)
        self.idx = torch.empty(k, dtype=torch.int32)
        self.tok = torch.empty(4096, dtype=torch.int32)

    def __del__(self):
        if _lib is None or not hasattr(_lib, "dec_free"):     # interpreter shutdown
            return
        if getattr(self, "M", None) is not None:
            _lib.dec_free(ctypes.byref(self.M))
            self.M = None
        for p in getattr(self, "huge", []):
            _lib.huge_free(p)
        self.huge = []

    @property
    def len(self):
        return self.M.len

    def crop(self, n):
        _lib.dec_set_len(ctypes.byref(self.M), min(n, self.M.len))

    def reset(self):
        self.crop(0)

    def forward(self, tokens, all=False):
        t = torch.as_tensor(tokens, dtype=torch.int32).reshape(-1)
        N = t.numel()
        self.tok[:N] = t
        out = self.out if not all or N <= 16 else torch.empty(N * self.V)
        n = _lib.dec_forward(ctypes.byref(self.M), self.tok.data_ptr(), N, int(all), out.data_ptr(), self.idx.data_ptr())
        assert n >= 0, "sequence longer than maxlen"
        if self.pq:
            return self.idx[:n].long(), out[:n]
        return out[:N * self.V].view(N, self.V) if all else out[:self.V]
