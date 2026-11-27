"""End-to-end speculative sampling (Leviathan et al.) on CPU, wall clock.

Target Qwen3-1.7B: all projections + lm_head on the bf16 kernel.
Drafters (Qwen3-0.6B): exact (bf16 kernel), lut (saved drafter.py build, LUT kernel),
q2 (2-bit g128 RTN on the 2-bit kernel; same speed as GPTQ, its alpha is GPTQ's ~0.07 or worse).
Usage: e2e.py DRAFTER [gamma] [n_prompts] [n_new]
"""
import sys, os, time, json, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib, fast
from transformers import DynamicCache
torch.manual_seed(0); torch.set_num_threads(int(os.environ.get("TT", "2")))
kind = sys.argv[1]; gamma = int(sys.argv[2]) if len(sys.argv) > 2 else 4
NP = int(sys.argv[3]) if len(sys.argv) > 3 else 8; NEW = int(sys.argv[4]) if len(sys.argv) > 4 else 128
PROMPT = 128


def swap(model, make):
    for n, m in list(model.named_modules()):
        if isinstance(m, (nn.Linear, lib.LUTLinear)) and (".layers." in n or n == "lm_head"):
            p, a = n.rsplit(".", 1) if "." in n else ("", n)
            setattr(model.get_submodule(p) if p else model, a, make(n, m))


def load_target():
    t = lib.load_target(torch.bfloat16)
    swap(t, lambda n, m: fast.FastBF16(m.weight.data, m.bias))
    return t


def load_drafter(kind):
    if kind == "lut":
        d = lib.load_draft(torch.float32)
        ck = torch.load(os.path.join(os.path.dirname(__file__), "lut_drafter.pt"))
        st, meta = ck["state"], ck["meta"]
        for n, mt in meta.items():
            mod = lib.LUTLinear.__new__(lib.LUTLinear); nn.Module.__init__(mod)
            for k in ("C", "K", "L", "m", "bits"): setattr(mod, k, mt[k])
            mod.had = mt["had"]
            for k in ("P", "Tq", "r", "s", "bias", "in_scale"):
                setattr(mod, k, st.get(f"{n}.{k}"))
            p, a = n.rsplit(".", 1); setattr(d.get_submodule(p), a, mod)
        d.load_state_dict({k: v for k, v in st.items() if "norm" in k}, strict=False)
        swap(d, lambda n, m: fast.FastLUT(m) if isinstance(m, lib.LUTLinear) else fast.FastBF16(m.weight.data))
        return d
    d = lib.load_draft(torch.bfloat16)
    if kind == "exact":
        swap(d, lambda n, m: fast.FastBF16(m.weight.data))
    elif kind == "q2":
        swap(d, lambda n, m: fast.FastBF16(m.weight.data) if n == "lm_head" else fast.FastQ(m.weight.data.float(), 2, 128))
    return d


def crop_to(c, L):
    n = c.get_seq_length() - L
    if n > 0: c.crop(-n)


@torch.no_grad()
def step(model, cache, toks):
    return model(toks[None], past_key_values=cache, use_cache=True).logits[0].float()


@torch.no_grad()
def autoregressive(target, prompt, n):
    c = DynamicCache(); step(target, c, prompt[:-1]); seq = prompt.tolist()
    t = time.perf_counter()
    while len(seq) < len(prompt) + n:
        p = step(target, c, torch.tensor(seq[-1:])).softmax(-1)[-1]
        seq.append(torch.multinomial(p, 1).item())
    return time.perf_counter() - t


@torch.no_grad()
def speculative(target, draft, prompt, n, gamma):
    tc, dc = DynamicCache(), DynamicCache()
    step(target, tc, prompt[:-1]); step(draft, dc, prompt[:-1])
    seq = prompt.tolist(); S0 = len(seq)
    rounds = acc = 0; td = tt = 0.0
    t0 = time.perf_counter()
    while len(seq) < S0 + n:
        S = len(seq)
        t = time.perf_counter()
        pend = torch.tensor(seq[dc.get_seq_length():]); xs, qs = [], []
        for _ in range(gamma):
            q = step(draft, dc, pend).softmax(-1)[-1]
            x = torch.multinomial(q, 1).item(); xs.append(x); qs.append(q); pend = torch.tensor([x])
        td += time.perf_counter() - t; t = time.perf_counter()
        ps = step(target, tc, torch.tensor(seq[tc.get_seq_length():] + xs)).softmax(-1)[-(gamma + 1):]
        tt += time.perf_counter() - t
        k = 0
        while k < gamma:
            x = xs[k]
            if torch.rand(()) < (ps[k, x] / qs[k][x]).clamp(max=1):
                k += 1
            else:
                break
        if k < gamma:
            r = (ps[k] - qs[k]).clamp(min=0); y = torch.multinomial(r / r.sum(), 1).item()
        else:
            y = torch.multinomial(ps[gamma], 1).item()
        seq += xs[:k] + [y]; rounds += 1; acc += k
        crop_to(tc, len(seq) - 1); crop_to(dc, len(seq) - 1)
    return time.perf_counter() - t0, len(seq) - S0, rounds, acc, td, tt


if __name__ == "__main__":
    ids, _ = lib.load_split("test")
    prompts = [ids[i, :PROMPT] for i in range(NP)]
    target = load_target()
    out = {"drafter": kind, "gamma": gamma, "n_prompts": NP, "new_tokens": NEW}
    if kind == "none":
        ts = [autoregressive(target, p, NEW) for p in prompts[:1]]   # warm-up
        ts = [autoregressive(target, p, NEW) for p in prompts]
        out["target_ms_per_tok"] = 1e3 * sum(ts) / (NP * NEW)
    else:
        draft = load_drafter(kind)
        speculative(target, draft, prompts[0], 16, gamma)              # warm-up
        R = [speculative(target, draft, p, NEW, gamma) for p in prompts]
        T, N, rounds, acc, td, tt = (sum(r[i] for r in R) for i in range(6))
        out.update(ms_per_tok=1e3 * T / N, tok_per_round=N / rounds, accept_frac=acc / (rounds * gamma),
                   draft_ms_per_step=1e3 * td / (rounds * gamma), target_ms_per_verify=1e3 * tt / rounds)
    print("RESULT " + json.dumps(out), flush=True)
