"""End-to-end speculative sampling on CPU, wall clock: speed/e2e.py with more drafter formats, the
second lookup kernel and the lookup output head.

Target Qwen3-1.7B: all projections + lm_head on the bf16 kernel (unchanged).
Drafters (Qwen3-0.6B):
  none   target alone (autoregressive)
  exact  bf16 kernel
  q4     4-bit RTN, groups of 128, on the k-bit kernel
  q2     2-bit RTN, groups of 128, on the k-bit kernel
  lut    a saved lookup drafter on the first lookup kernel (kernels.c)
  stub   every drafter projection returns zeros (nothing is accepted): what a draft step costs
         outside the projections and the head in this PyTorch harness
  lut2   the same drafter on the second lookup kernel (kernels2.c); --mode int needs pow2-format tables
--head pq:FILE replaces the drafter's bf16 output head by the lookup head (vocab/pq.py); the
drafter then proposes from softmax over the shortlist, and verification is unchanged.

Usage: e2e2.py --drafter lut2 --lut runs/base572_pow2.pt --head pq:runs/vocab/head_base572_pow2_L4.pt --gamma 3
"""
import argparse, json, os, sys, time, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib, xlib, fast, fast2
from transformers import DynamicCache

ap = argparse.ArgumentParser()
ap.add_argument("--drafter", default="none", choices=["none", "exact", "q4", "q2", "lut", "lut2", "stub"])
ap.add_argument("--lut", default=None)
ap.add_argument("--dense", default=None, help="with --drafter exact: a joint-trained checkpoint (joint/train.py), LoRA merged, on the bf16 kernel")
ap.add_argument("--head", default="bf16")
ap.add_argument("--k", type=int, default=64)
ap.add_argument("--gamma", type=int, nargs="+", default=[4])
ap.add_argument("--np", type=int, default=16)
ap.add_argument("--new", type=int, default=128)
ap.add_argument("--prompts", default="testbig")
ap.add_argument("--pf", type=int, default=4)
ap.add_argument("--mode", default="float", choices=["float", "int"])
ap.add_argument("--out", default="speed/e2e2.jsonl")
ap.add_argument("--tag", default="")
a = ap.parse_args()
torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("TT", "2")))
PROMPT = 128


def swap(model, make):
    for n, m in list(model.named_modules()):
        if isinstance(m, (nn.Linear, lib.LUTLinear)) and (".layers." in n or n == "lm_head"):
            p, at = n.rsplit(".", 1) if "." in n else ("", n)
            setattr(model.get_submodule(p) if p else model, at, make(n, m))


def load_target():
    t = lib.load_target(torch.bfloat16)
    swap(t, lambda n, m: fast.FastBF16(m.weight.data, m.bias))
    return t


def load_drafter(kind):
    if kind in ("lut", "lut2"):
        d = xlib.load_lut(a.lut)
        Wh = d.lm_head.weight.data
        mk = (lambda m: fast.FastLUT(m)) if kind == "lut" else (lambda m: fast2.FastLUT2(m, pf=a.pf, mode=a.mode))
        swap(d, lambda n, m: mk(m) if isinstance(m, lib.LUTLinear) else fast.FastBF16(m.weight.data))
    else:
        if a.dense:
            sys.path.insert(0, os.path.join(lib.ROOT, "joint"))
            from common import load_dense, merge_dense
            dft = torch.load(a.dense, map_location="cpu")["drafter"]
            d = load_dense(next((v.shape[0] for n, v in dft.items() if n.endswith(".A")), 0))
            nm = dict(d.named_parameters())
            with torch.no_grad():
                for n, v in dft.items():
                    nm[n].copy_(v)
            d = merge_dense(d).to(torch.bfloat16).eval()
        else:
            d = lib.load_draft(torch.bfloat16)
        Wh = d.lm_head.weight.data
        if kind == "stub":      # every projection and the head return zeros: the cost of everything else in a step
            class Zero(nn.Module):
                def __init__(self, m):
                    super().__init__(); self.m = m
                def forward(self, x):
                    return x.new_zeros(*x.shape[:-1], self.m)
            swap(d, lambda n, m: Zero(m.out_features))
            return d
        if kind == "exact":
            swap(d, lambda n, m: fast.FastBF16(m.weight.data))
        else:
            b = int(kind[1])
            swap(d, lambda n, m: fast.FastBF16(m.weight.data) if n == "lm_head" else fast.FastQ(m.weight.data.float(), b, 128))
    if a.head.startswith("pq:"):
        d.lm_head = fast2.FastPQHead(torch.load(a.head[3:]), Wh, k=a.k)
    return d


def crop_to(c, L):
    n = c.get_seq_length() - L
    if n > 0:
        c.crop(-n)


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
    ids = xlib.load_ids(a.prompts)
    prompts = [ids[i, :PROMPT] for i in range(a.np)]
    target = load_target()
    base = dict(drafter=a.drafter, lut=a.lut, dense=a.dense, head=a.head, k=a.k, n_prompts=a.np, new_tokens=a.new, tag=a.tag,
                threads=os.environ.get("THREADS", "8"), torch_threads=torch.get_num_threads())
    rows = []
    if a.drafter == "none":
        autoregressive(target, prompts[0], 16)
        ts = [autoregressive(target, p, a.new) for p in prompts]
        rows.append(dict(base, ms_per_tok=1e3 * sum(ts) / (a.np * a.new)))
    else:
        draft = load_drafter(a.drafter)
        speculative(target, draft, prompts[0], 16, a.gamma[0])
        for g in a.gamma:
            torch.manual_seed(0)
            R = [speculative(target, draft, p, a.new, g) for p in prompts]
            T, N, rounds, acc, td, tt = (sum(r[i] for r in R) for i in range(6))
            rows.append(dict(base, gamma=g, ms_per_tok=1e3 * T / N, tok_per_round=N / rounds, accept_frac=acc / (rounds * g),
                             draft_ms_per_step=1e3 * td / (rounds * g), target_ms_per_verify=1e3 * tt / rounds))
            print("RESULT " + json.dumps(rows[-1]), flush=True)
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if a.drafter == "none":
        print("RESULT " + json.dumps(rows[-1]), flush=True)
