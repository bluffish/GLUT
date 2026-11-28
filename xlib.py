"""Shared helpers for the extensions: lookup output head (vocab/), table training (qat/), and the
second set of CPU kernels (speed/*2*).

Data: more calibration, training and larger held-out sets, cut from wikitext-103 with the same text
filter as prepare.py and from regions that prepare.py's calib/val/test do not use.
Evaluation: acceptance against the target computed online (no cached probabilities), per sequence,
so that bootstrap intervals and paired differences are available.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import lib

SEQ = 256
EMAX = 7   # largest right shift of a codebook's table relative to the coarsest codebook (pow2 format)


# ---------------------------------------------------------------- data
def _tok_lines(tok, lines, block=2000):
    out = []
    for i in range(0, len(lines), block):
        out.append(tok("\n".join(lines[i:i + block]), return_tensors="pt").input_ids[0])
    return torch.cat(out)


def wikitext_ids(tok, split, n, skip=0):
    """n sequences of SEQ tokens from a wikitext-103 split (or slice), paragraphs over 200 characters."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    ids = _tok_lines(tok, [t for t in ds["text"] if len(t) > 200])
    assert ids.numel() >= skip + n * SEQ, f"{split}: {ids.numel()} tokens < {skip + n * SEQ}"
    return ids[skip:skip + n * SEQ].view(n, SEQ).clone()


def build_data(n_more=512, n_train=62500, n_valbig=64, n_testbig=128):
    """more_ids: extra calibration sequences (train lines 20000-40000; prepare.py's calib is cut from
    the first 20000 lines). train_ids: table-training sequences (train lines from 40000 on).
    valbig/testbig: held-out sequences that follow prepare.py's val/test in the same token streams."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(lib.DRAFT)
    os.makedirs(lib.DATA, exist_ok=True)
    jobs = [("more", "train[20000:40000]", n_more, 0),
            ("valbig", "validation", n_valbig, 10000 + 8 * SEQ),
            ("testbig", "test", n_testbig, 10000 + 16 * SEQ),
            ("train", "train[40000:500000]", n_train, 0)]
    for name, split, n, skip in jobs:
        path = f"{lib.DATA}/{name}_ids.pt"
        if os.path.exists(path):
            continue
        ids = wikitext_ids(tok, split, n, skip)
        torch.save(ids, path)
        print(name, tuple(ids.shape), flush=True)


def load_ids(name):
    return torch.load(f"{lib.DATA}/{name}_ids.pt")


# ---------------------------------------------------------------- lookup drafters on disk
def load_lut(path, dtype=torch.float32):
    """Qwen3-0.6B with every projection a lib.LUTLinear, from a {'state', 'meta'} file
    (speed/build_save.py format). Buffers are registered, so .to(device) moves them."""
    d = lib.load_draft(dtype)
    ck = torch.load(path, map_location="cpu")
    st, meta = ck["state"], ck["meta"]
    for n, mt in meta.items():
        mod = lib.LUTLinear.__new__(lib.LUTLinear)
        nn.Module.__init__(mod)
        for k in ("C", "K", "L", "m", "bits"):
            setattr(mod, k, mt[k])
        mod.had = mt["had"]
        for k in ("P", "Tq", "r", "s", "bias", "in_scale"):
            mod.register_buffer(k, st.get(f"{n}.{k}"))
        p, a = n.rsplit(".", 1)
        setattr(d.get_submodule(p), a, mod)
    d.load_state_dict({k: v for k, v in st.items() if "norm" in k}, strict=False)
    return d.eval()


def save_lut(model, path, **extra):
    names = [n for n, m in model.named_modules() if isinstance(m, lib.LUTLinear)]
    meta = {n: dict(C=m.C, K=m.K, L=m.L, m=m.m, bits=m.bits, had=m.had)
            for n in names for m in [model.get_submodule(n)]}
    torch.save({"state": model.state_dict(), "meta": meta, **extra}, path)


def bytes_frac(model):
    luts = [m for m in model.modules() if isinstance(m, lib.LUTLinear)]
    fp16 = sum(2 * m.C * m.L * m.m for m in luts)
    return sum(m.bytes_per_token() for m in luts) / fp16


# ---------------------------------------------------------------- pow2 table format
def quant_parts(T, pow2=True, emax=EMAX):
    """int8 quantization of a float table T [C, K, m], as lib.LUTLinear does after drafter.center():
    per-(codebook, column) midrange into the bias, per-column range r, per-codebook step s.
    With pow2, s is rounded up to s_max * 2^-e, e in 0..emax, so that rows of different codebooks can
    be added as integers after a shift. Returns q (integer-valued float), s [C], r [m], mid [C, m]."""
    mid = (T.amax(1) + T.amin(1)) / 2
    Tc = T - mid[:, None, :]
    r = Tc.abs().amax((0, 1)).clamp(min=1e-12)
    Tn = Tc / r
    s = Tn.abs().amax((1, 2)).clamp(min=1e-12) / 127
    if pow2:
        smax = s.max()
        e = torch.floor(torch.log2(smax / s)).clamp(0, emax)
        s = smax * torch.pow(2.0, -e)
    q = (Tn / s[:, None, None]).round().clamp(-128, 127)
    return q, s, r, mid


@torch.no_grad()
def requant(mod, pow2=True, emax=EMAX):
    """Re-quantize a lib.LUTLinear in place into the pow2 format (emax=0: one step for all codebooks)."""
    T = mod.Tq.float() * mod.s[:, None, None] * mod.r
    q, s, r, mid = quant_parts(T, pow2, emax)
    mod.Tq.copy_(q.to(torch.int8))
    mod.s.copy_(s)
    mod.r.copy_(r)
    b = mid.sum(0)
    if mod.bias is None:
        mod.register_buffer("bias", b)
    else:
        mod.bias.add_(b)
    return mod


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def eval_online(model, target, ids, bs=2, dev="cuda"):
    """Per-sequence acceptance alpha = mean_t sum_v min(p_target, q_draft), greedy agreement and
    KL(target || draft), with the target run on the same batch."""
    per = {"alpha": [], "greedy": [], "kl": []}
    for i in range(0, ids.shape[0], bs):
        b = ids[i:i + bs].to(dev)
        lp = F.log_softmax(target(b).logits.float(), -1)
        lq = F.log_softmax(model(b).logits.float(), -1)
        p = lp.exp()
        per["alpha"] += torch.minimum(p, lq.exp()).sum(-1).mean(-1).tolist()
        per["greedy"] += (lq.argmax(-1) == lp.argmax(-1)).float().mean(-1).tolist()
        per["kl"] += (p * (lp - lq)).sum(-1).mean(-1).tolist()
        del lp, lq, p
    return per


def bootstrap(x, n=2000, seed=0):
    x = np.asarray(x, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    means = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(per):
    a, lo, hi = bootstrap(per["alpha"])
    return dict(alpha=round(a, 4), alpha_lo=round(lo, 4), alpha_hi=round(hi, 4),
                greedy=round(float(np.mean(per["greedy"])), 4), kl=round(float(np.mean(per["kl"])), 4),
                n_seq=len(per["alpha"]))


def eval_sets(model, target, sets=("val", "test", "valbig", "testbig"), dev="cuda", bs=2):
    """{set: summary} and {set: per-sequence alpha}."""
    out, per = {}, {}
    for s in sets:
        p = eval_online(model, target, load_ids(s), bs, dev)
        out[s], per[s] = summarize(p), p["alpha"]
    return out, per


if __name__ == "__main__":
    build_data()
