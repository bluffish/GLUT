"""ctypes front end of decode.c: build a C model from a Hugging Face Qwen3 model (dense or with
lib.LUTLinear projections) and run the whole decode loop in C. Build: speed/build.sh (libdec.so)."""
import ctypes, os, sys, torch, torch.nn as nn

_d = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _d); sys.path.insert(0, os.path.dirname(_d))
import lib, fast, fast2

vp, ci, cf = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
_dec = ctypes.CDLL(os.path.join(_d, "libdec.so"))


class Proj(ctypes.Structure):
    _fields_ = [(k, ci) for k in ("kind", "d", "m", "bits", "g", "C", "K", "L", "encode", "pf")] + [(f"a{i}", vp) for i in range(7)]


class Layer(ctypes.Structure):
    _fields_ = [(k, vp) for k in ("n1", "n2", "qn", "kn")] + [(k, Proj) for k in ("q", "k", "v", "o", "gate", "up", "down")]


class Model(ctypes.Structure):
    _fields_ = [(k, ci) for k in ("n_layers", "d", "n_heads", "n_kv", "hd", "inter", "V", "max_T")] + \
               [("eps", cf), ("theta", cf), ("embed", vp), ("norm", vp), ("layers", ctypes.POINTER(Layer))] + \
               [(k, ci) for k in ("head_kind", "hC", "hL", "hk")] + [(k, vp) for k in ("Wh", "hP", "hscale", "hcodes")]


MP = ctypes.POINTER(Model)
_dec.dec_new_state.restype = vp; _dec.dec_new_state.argtypes = [MP]
_dec.dec_free_state.argtypes = [vp]
_dec.dec_reset.argtypes = [vp]
_dec.dec_forward.argtypes = [MP, vp, vp, ci, vp, ci]
_dec.dec_logits.argtypes = [MP, vp, ci, vp]
_dec.dec_spec.argtypes = [MP, vp, MP, vp, vp, ci, ci, ci, ctypes.c_uint64, vp, vp]
_dec.dec_ar.argtypes = [MP, vp, vp, ci, ci, ctypes.c_uint64, vp, vp]
_dec.dec_set_threads.argtypes = [ci]
_dec.dec_set_threads(int(os.environ.get("THREADS", "8")))
_ptr = lambda t: None if t is None else t.data_ptr()


class CModel:
    """kind: how the 7 projections per layer run.
      bf16         dense weights on the bf16 kernel
      q4 / q2      k-bit RTN, groups of 128, on the k-bit kernel
      lut          lib.LUTLinear on the first lookup kernel (kernels.c)
      lut2f        lib.LUTLinear on the second lookup kernel, float accumulation, any table steps
      lut2i        the same kernel with integer accumulation; needs power-of-two table steps
      zero         every projection returns zeros
    head: None for the bf16 output matrix, or a lookup head dict (vocab/pq.py) with shortlist k."""

    def __init__(self, hf, kind="bf16", head=None, k=1024, pf=4, max_T=1024):
        cfg = hf.config
        self.kind, self.pf, self.keep = kind, pf, []
        M = Model()
        M.n_layers, M.d, M.n_heads, M.n_kv = cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
        M.hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        M.inter, M.V, M.max_T = cfg.intermediate_size, cfg.vocab_size, max_T
        theta = getattr(cfg, "rope_theta", None) or (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta")
        assert theta, "rope_theta not found in the config"
        M.eps, M.theta = cfg.rms_norm_eps, float(theta)
        layers = (Layer * M.n_layers)()
        for i, blk in enumerate(hf.model.layers):
            at, mlp, L = blk.self_attn, blk.mlp, layers[i]
            L.n1, L.n2 = self._f(blk.input_layernorm.weight), self._f(blk.post_attention_layernorm.weight)
            L.qn, L.kn = self._f(at.q_norm.weight), self._f(at.k_norm.weight)
            L.q = self._proj(at.q_proj); L.k = self._proj(at.k_proj, at.q_proj); L.v = self._proj(at.v_proj, at.q_proj)
            L.o = self._proj(at.o_proj)
            L.gate = self._proj(mlp.gate_proj); L.up = self._proj(mlp.up_proj, mlp.gate_proj); L.down = self._proj(mlp.down_proj)
        self.keep.append(layers)
        M.layers = ctypes.cast(layers, ctypes.POINTER(Layer))
        M.norm = self._f(hf.model.norm.weight)
        emb = hf.model.embed_tokens.weight.data.to(torch.bfloat16).contiguous().view(torch.int16)
        Wh = hf.lm_head.weight.data
        assert tuple(Wh.shape) == (M.V, M.d) and tuple(emb.shape) == (M.V, M.d)
        self.keep.append(emb); M.embed = emb.data_ptr()
        if head is None:
            fh = fast.FastBF16(Wh)
            self.keep.append(fh); M.head_kind, M.Wh = 0, fh.W.data_ptr()
        else:
            ph = fast2.FastPQHead(head, Wh, k=k)
            assert k <= 8192
            self.keep.append(ph)
            M.head_kind, M.hC, M.hL, M.hk = 1, ph.C, ph.L, k
            M.Wh, M.hP, M.hscale, M.hcodes = ph.W.data_ptr(), ph.P.data_ptr(), _ptr(ph.scale), ph.codes
        self.M = M
        self.state = _dec.dec_new_state(ctypes.byref(M))

    def _f(self, t):
        t = t.detach().float().contiguous()
        self.keep.append(t)
        return t.data_ptr()

    def _proj(self, m, first=None):
        p, kind = Proj(), self.kind
        if kind == "zero":
            p.kind = 5
            p.m = m.m if isinstance(m, lib.LUTLinear) else m.out_features
            return p
        if isinstance(m, lib.LUTLinear):
            p.C, p.K, p.L, p.m, p.d = m.C, m.K, m.L, m.m, m.C * m.L
            if kind == "lut":
                f = fast.FastLUT(m)
                p.kind = 2
                p.a0, p.a1, p.a2, p.a3, p.a4, p.a6 = f.P.data_ptr(), f.Pn.data_ptr(), f.Tq.data_ptr(), f.s.data_ptr(), f.r.data_ptr(), _ptr(f.bias)
            else:
                assert kind in ("lut2f", "lut2i"), kind
                f = fast2.FastLUT2(m, pf=self.pf, share=False, huge=True, mode="int" if kind == "lut2i" else "float")
                p.pf = self.pf
                same = first is not None and isinstance(first, lib.LUTLinear) and first.P.shape == m.P.shape and torch.equal(first.P, m.P)
                p.encode = 0 if same else 1
                if kind == "lut2i":
                    p.kind = 4
                    p.a0, p.a1, p.a2, p.a3, p.a4, p.a5, p.a6 = f.ptrs
                else:
                    p.kind = 3
                    p.a0, p.a1, p.a2, p.a3, p.a4, p.a6 = f.ptrs
        else:
            W = m.weight.data
            p.m, p.d = W.shape
            if kind in ("q4", "q2"):
                f = fast.FastQ(W.float(), int(kind[1]), 128)
                p.kind, p.bits, p.g = 1, int(kind[1]), 128
                p.a0, p.a1, p.a2 = f.Q.data_ptr(), f.S.data_ptr(), f.Z.data_ptr()
            else:
                assert kind == "bf16", f"{kind} needs lookup projections"
                f = fast.FastBF16(W, None if m.bias is None else m.bias.data)
                p.kind = 0
                p.a0, p.a6 = f.W.data_ptr(), _ptr(f.bias)
        self.keep.append(f)
        return p

    # ---- pieces, for checks
    def logits(self, ids):
        """Full-vocabulary logits [N, V] of a token sequence through the bf16 output matrix (from an empty cache)."""
        ids = torch.as_tensor(ids, dtype=torch.int32).contiguous()
        N = ids.numel()
        hid = torch.empty(N, self.M.d)
        _dec.dec_reset(self.state)
        _dec.dec_forward(ctypes.byref(self.M), self.state, ids.data_ptr(), N, hid.data_ptr(), N)
        out = torch.empty(N, self.M.V)
        _dec.dec_logits(ctypes.byref(self.M), hid.data_ptr(), N, out.data_ptr())
        return out


def generate(target, prompt, n_new, seed=0):
    """The target alone. Returns (stats, tokens)."""
    prompt = torch.as_tensor(prompt, dtype=torch.int32).contiguous()
    st = (ctypes.c_double * 8)()
    seq = torch.zeros(prompt.numel() + n_new + 64, dtype=torch.int32)
    _dec.dec_ar(ctypes.byref(target.M), target.state, prompt.data_ptr(), prompt.numel(), n_new, seed, st, seq.data_ptr())
    return list(st), seq[:prompt.numel() + int(st[3])]


def speculative(target, draft, prompt, n_new, gamma, seed=0):
    """Speculative sampling. stats: seconds total, drafting, verifying, tokens, rounds, accepted, draft steps."""
    prompt = torch.as_tensor(prompt, dtype=torch.int32).contiguous()
    assert 1 <= gamma <= 7 and prompt.numel() + n_new + gamma + 2 <= target.M.max_T
    st = (ctypes.c_double * 8)()
    seq = torch.zeros(prompt.numel() + n_new + 64, dtype=torch.int32)
    _dec.dec_spec(ctypes.byref(target.M), target.state, ctypes.byref(draft.M), draft.state, prompt.data_ptr(), prompt.numel(),
                  n_new, gamma, seed, st, seq.data_ptr())
    return list(st), seq[:prompt.numel() + int(st[3])]
