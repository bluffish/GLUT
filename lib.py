"""Core library: the lookup-table linear layer (LUTLinear), byte accounting, installation of
drafter specs into Qwen3-0.6B, and acceptance-rate evaluation against Qwen3-1.7B target
probabilities.
"""
import math, os, time, gc
import torch, torch.nn as nn, torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
DRAFT = os.environ.get("GLUT_DRAFT", "Qwen/Qwen3-0.6B")
TARGET = os.environ.get("GLUT_TARGET", "Qwen/Qwen3-1.7B")
BUDGET = 0.1406        # bytes read per token, as a fraction of the fp16 projections (= 2-bit weights with group size 128)
STORAGE_CAP = 4.0      # total table entries <= 4 x (number of fp16 weights)
torch.set_num_threads(int(os.environ.get("THREADS", "8")))


def load_draft(dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(DRAFT, dtype=dtype).eval()


def load_target(dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(TARGET, dtype=dtype).eval()


def projections(model):
    """Ordered {name: nn.Linear} for the 7 projections in each decoder layer."""
    return {n: m for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and ".layers." in n}


def fwht(x, b):
    """Blockwise normalized Walsh-Hadamard transform over the last dim (adds only)."""
    sh = x.shape
    x = x.reshape(-1, sh[-1] // b, b)
    h = 1
    while h < b:
        x = x.view(x.shape[0], x.shape[1], -1, 2, h)
        a, c = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a + c, a - c), dim=-2)
        h *= 2
    return (x.reshape(sh) / math.sqrt(b))


class LUTLinear(nn.Module):
    """y = sum_c T[c, code_c(x), :] + bias.  No multiply by weights at run time.

    Encoder: x -> x * in_scale (optional, d mults) -> blockwise Hadamard (optional,
    adds only) -> split into C subvectors of length L -> nearest of K prototypes.
    Tables are stored as signed ints of `bits` bits with scale s_c * r_j.
    """
    def __init__(self, P, T, bits=8, bias=None, in_scale=None, had_block=0):
        super().__init__()
        C, K, L = P.shape
        assert T.shape[:2] == (C, K), (P.shape, T.shape)
        assert bits in (4, 8, 16)
        if had_block:
            assert had_block & (had_block - 1) == 0 and (C * L) % had_block == 0
        self.C, self.K, self.L, self.m, self.bits, self.had = C, K, L, T.shape[2], bits, had_block
        self.register_buffer("P", P.float().contiguous())
        T = T.float()
        if bits == 16:
            self.register_buffer("Tq", T.half())
            self.register_buffer("r", torch.ones(self.m))
            self.register_buffer("s", torch.ones(C))
        else:
            qmax = 2 ** (bits - 1) - 1
            r = T.abs().amax(dim=(0, 1)).clamp(min=1e-12)          # per output column
            Tn = T / r
            s = Tn.abs().amax(dim=(1, 2)).clamp(min=1e-12) / qmax  # per codebook
            self.register_buffer("Tq", (Tn / s[:, None, None]).round().clamp(-qmax - 1, qmax).to(torch.int8))
            self.register_buffer("r", r)
            self.register_buffer("s", s)
        self.register_buffer("bias", None if bias is None else bias.float())
        self.register_buffer("in_scale", None if in_scale is None else in_scale.float())

    def encode(self, x):
        if self.in_scale is not None:
            x = x * self.in_scale
        if self.had:
            x = fwht(x, self.had)
        xs = x.reshape(-1, self.C, self.L).transpose(0, 1)            # C,N,L
        d = (xs * xs).sum(-1, keepdim=True) - 2 * xs @ self.P.transpose(1, 2) \
            + (self.P * self.P).sum(-1)[:, None, :]
        return d.argmin(-1).transpose(0, 1)                            # N,C

    def forward(self, x):
        sh = x.shape
        codes = self.encode(x.float())
        idx = codes + torch.arange(self.C, device=codes.device) * self.K
        W = (self.Tq.float() * self.s[:, None, None]).reshape(self.C * self.K, self.m)
        y = F.embedding_bag(idx, W, mode="sum") * self.r
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*sh[:-1], self.m).to(x.dtype)

    def bytes_per_token(self):
        tab = self.C * self.m * self.bits / 8             # one row per codebook
        proto = self.C * self.K * self.L * 2              # all prototypes read to encode
        extra = 2 * (self.m + self.C) + (0 if self.in_scale is None else 2 * self.C * self.L) \
            + (0 if self.bias is None else 2 * self.m)
        return tab + proto + extra

    def storage_entries(self):
        return self.C * self.K * self.m


def install(model, name, spec):
    """Replace projection `name` in `model` with LUTLinear(**spec). Returns the module."""
    parent_name, attr = name.rsplit(".", 1)
    parent = model.get_submodule(parent_name)
    old = getattr(parent, attr)
    assert isinstance(old, nn.Linear), f"{name} already replaced"
    d, m = old.in_features, old.out_features
    P, T = spec["P"], spec["T"]
    assert P.shape[0] * P.shape[2] == d, f"{name}: C*L must equal d={d}"
    assert T.shape[2] == m, f"{name}: T last dim must equal m={m}"
    allowed = {"P", "T", "bits", "bias", "in_scale", "had_block"}
    assert set(spec) <= allowed, f"{name}: unknown spec keys {set(spec) - allowed}"
    mod = LUTLinear(**spec)
    setattr(parent, attr, mod)
    return mod


def fp16_bytes(model_or_shapes):
    return sum(2 * m.in_features * m.out_features for m in projections(model_or_shapes).values())


def load_split(split):
    ids = torch.load(os.path.join(DATA, f"{split}_ids.pt"))
    Pt = torch.load(os.path.join(DATA, f"{split}_target_probs.pt"), mmap=True)
    return ids, Pt


@torch.no_grad()
def evaluate(model, ids, Pt, ref=None, bs=2):
    """alpha = E[sum_v min(p_target, q_draft)]: expected per-token acceptance of
    speculative sampling; greedy = top-1 agreement; also KL(target || draft)."""
    a = g = kl = n = 0.0
    qs = []
    for i in range(0, ids.shape[0], bs):
        b = ids[i:i + bs]
        lq = F.log_softmax(model(b).logits.float(), -1)
        q = lq.exp()
        pt = Pt[i:i + bs].float()
        a += torch.minimum(pt, q).sum(-1).sum().item()
        g += (q.argmax(-1) == pt.argmax(-1)).sum().item()
        kl += (pt * (pt.clamp(min=1e-12).log() - lq)).sum(-1).sum().item()
        n += q.shape[0] * q.shape[1]
    return {"alpha": a / n, "greedy": g / n, "kl_target": kl / n}


def speedup(alpha, c, gamma=5):
    """Expected walltime speedup of speculative decoding (Leviathan et al. 2023)."""
    if alpha >= 1:
        return (gamma + 1) / (gamma * c + 1)
    return (1 - alpha ** (gamma + 1)) / ((1 - alpha) * (gamma * c + 1))
