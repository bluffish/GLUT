"""End-to-end speculative sampling on CPU with the fused decoder (speed/decode.c): the drafter and the
target each run as one C call per forward step, so the Python and PyTorch work per step is only
sampling and the accept/reject test. Same algorithm and protocol as speed/e2e2.py.

Target: lib.TARGET (GLUT_TARGET), all projections bf16.
Drafter: none (target alone) | exact | dense:CKPT (joint/train.py checkpoint) | lut:FILE (xlib.load_lut)
--head pq:FILE  lookup output head for the drafter (vocab/run.py), shortlist --k
--check         compare the fused models with the PyTorch models instead of timing (teacher-forced)

Usage: e2e3.py --drafter lut:runs/q_pow2/lut.pt --head pq:runs/vocab/head_lut_L2.pt --gamma 2 3
"""
import argparse, json, os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib, xlib
from fused import FusedQwen3

ap = argparse.ArgumentParser()
ap.add_argument("--drafter", default="none")
ap.add_argument("--head", default="bf16")
ap.add_argument("--k", type=int, default=1024)
ap.add_argument("--gamma", type=int, nargs="+", default=[3])
ap.add_argument("--np", type=int, default=16)
ap.add_argument("--new", type=int, default=64)
ap.add_argument("--prompts", default="testbig")
ap.add_argument("--check", action="store_true")
ap.add_argument("--out", default="speed/e2e3.jsonl")
ap.add_argument("--tag", default="")
PROMPT = 128


def sample(p):
    """One draw from the probabilities p (1-D, need not sum to 1) by inverse CDF. Same distribution as
    torch.multinomial(p, 1), which takes ~4 ms over the 152k-token vocabulary on CPU; this takes microseconds."""
    c = p.cumsum(0)
    return min(int(torch.searchsorted(c, torch.rand(()) * c[-1], right=True)), p.numel() - 1)


def load_drafter(spec):
    if spec == "exact":
        return lib.load_draft(torch.bfloat16)
    if spec.startswith("dense:"):
        sys.path.insert(0, os.path.join(lib.ROOT, "joint"))
        from common import load_dense, merge_dense
        dft = torch.load(spec[6:], map_location="cpu")["drafter"]
        m = load_dense(next((v.shape[0] for n, v in dft.items() if n.endswith(".A")), 0))
        nm = dict(m.named_parameters())
        with torch.no_grad():
            for n, v in dft.items():
                nm[n].copy_(v)
        return merge_dense(m).to(torch.bfloat16).eval()
    assert spec.startswith("lut:"), spec
    return xlib.load_lut(spec[4:])


class Draft:
    """Fused drafter that returns the proposal distribution q over the whole vocabulary."""
    def __init__(self, model, head, k):
        self.f = FusedQwen3(model, head=None if head == "bf16" else head[3:], k=k)
        self.V = self.f.V

    def q(self, toks):
        if self.f.pq:
            idx, lg = self.f.forward(toks)
            return torch.zeros(self.V).index_copy_(0, idx, lg.softmax(-1))
        return self.f.forward(toks).softmax(-1)

    def step(self, toks):
        """Sample the next draft token: (token, its probability, the proposal). With the lookup head the
        proposal stays a shortlist (ids, probs) and is spread over the vocabulary only if needed (dense)."""
        if self.f.pq:
            idx, lg = self.f.forward(toks)
            p = lg.softmax(-1)
            j = sample(p)
            return int(idx[j]), float(p[j]), (idx, p)
        q = self.f.forward(toks).softmax(-1)
        x = sample(q)
        return x, float(q[x]), q

    def dense(self, q):
        if isinstance(q, tuple):
            return torch.zeros(self.V).index_copy_(0, q[0], q[1])
        return q


@torch.no_grad()
def autoregressive(T, prompt, n):
    T.reset(); T.forward(prompt[:-1]); seq = prompt.tolist()
    t = time.perf_counter()
    while len(seq) < len(prompt) + n:
        p = T.forward(seq[-1:]).softmax(-1)
        seq.append(sample(p))
    return time.perf_counter() - t


@torch.no_grad()
def speculative(T, D, prompt, n, gamma):
    T.reset(); D.f.reset()
    T.forward(prompt[:-1]); D.f.forward(prompt[:-1])
    seq = prompt.tolist(); S0 = len(seq)
    rounds = acc = 0; td = tt = 0.0
    t0 = time.perf_counter()
    while len(seq) < S0 + n:
        t = time.perf_counter()
        pend = seq[D.f.len:]; xs, qx, qs = [], [], []
        for _ in range(gamma):
            x, px, q = D.step(pend)
            xs.append(x); qx.append(px); qs.append(q); pend = [x]
        td += time.perf_counter() - t; t = time.perf_counter()
        ps = T.forward(seq[T.len:] + xs, all=True)[-(gamma + 1):].softmax(-1)
        tt += time.perf_counter() - t
        k = 0
        while k < gamma:
            x = xs[k]
            if torch.rand(()).item() < min(1.0, ps[k, x].item() / qx[k]):
                k += 1
            else:
                break
        if k < gamma:
            r = (ps[k] - D.dense(qs[k])).clamp(min=0); y = sample(r)
        else:
            y = sample(ps[gamma])
        seq += xs[:k] + [y]; rounds += 1; acc += k
        T.crop(len(seq) - 1); D.f.crop(len(seq) - 1)
    return time.perf_counter() - t0, len(seq) - S0, rounds, acc, td, tt


@torch.no_grad()
def check(target, T, dmodel, D, ids, n_new=64):
    """Teacher-forced on held-out text: the fused models one token at a time against the PyTorch models
    (fp32 for the drafter) run on the whole sequence. TV = total variation between their distributions;
    alpha = acceptance of drafter against target, computed both ways."""
    ref_d = dmodel.float() if dmodel is not None else None
    out = {"tv_target": [], "tv_draft": [], "top1_target": [], "top1_draft": [], "alpha_fused": [], "alpha_ref": []}
    for s in ids:
        s = s[:PROMPT + n_new]
        pr = F.softmax(target(s[None]).logits[0, PROMPT - 1:-1].float(), -1)
        T.reset(); T.forward(s[:PROMPT - 1])
        pf = torch.stack([T.forward(s[PROMPT - 1 + i:PROMPT + i]).softmax(-1) for i in range(n_new)])
        T.reset(); T.forward(s[:PROMPT - 1])
        pa = T.forward(s[PROMPT - 1:PROMPT - 1 + n_new], all=True).softmax(-1)      # the same tokens in one batched call
        out["tv_target"].append(0.5 * (pf - pr).abs().sum(-1).mean().item())
        out["top1_target"].append((pf.argmax(-1) == pr.argmax(-1)).float().mean().item())
        out.setdefault("tv_target_batched", []).append(0.5 * (pa - pf).abs().sum(-1).mean().item())
        if D is None:
            continue
        logits = ref_d(s[None]).logits[0, PROMPT - 1:-1].float()
        if D.f.pq:
            qr = torch.zeros_like(logits)
            for i in range(n_new):          # the reference shortlist: the exact top-k logits, as the head approximates
                v, j = logits[i].topk(D.f.k); qr[i].index_copy_(0, j, v.softmax(-1))
        else:
            qr = logits.softmax(-1)
        D.f.reset(); D.f.forward(s[:PROMPT - 1])
        qf = torch.stack([D.q(s[PROMPT - 1 + i:PROMPT + i]) for i in range(n_new)])
        out["tv_draft"].append(0.5 * (qf - qr).abs().sum(-1).mean().item())
        out["top1_draft"].append((qf.argmax(-1) == qr.argmax(-1)).float().mean().item())
        out["alpha_fused"].append(torch.minimum(pf, qf).sum(-1).mean().item())
        out["alpha_ref"].append(torch.minimum(pr, qr).sum(-1).mean().item())
    return {k: round(sum(v) / len(v), 4) for k, v in out.items() if v}


if __name__ == "__main__":
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("TT", "8")))
    ids = xlib.load_ids(a.prompts)
    prompts = [ids[i, :PROMPT] for i in range(a.np)]
    t0 = time.time()
    target = lib.load_target(torch.bfloat16)
    T = FusedQwen3(target, maxlen=1024)
    dmodel = None if a.drafter == "none" else load_drafter(a.drafter)
    D = None if dmodel is None else Draft(dmodel, a.head, a.k)
    print(f"loaded target {lib.TARGET} ({','.join(T.kinds)}), drafter {a.drafter} "
          f"({'-' if D is None else ','.join(D.f.kinds)}), {time.time() - t0:.0f}s", flush=True)
    base = dict(fused=True, target=lib.TARGET, drafter=a.drafter, head=a.head, k=a.k, n_prompts=a.np, new_tokens=a.new,
                tag=a.tag, threads=os.environ.get("THREADS", "8"), torch_threads=torch.get_num_threads())
    if a.check:
        r = check(target, T, dmodel, D, ids[a.np:a.np + 4])
        print("CHECK " + json.dumps(dict(base, **r)), flush=True)
        sys.exit(0)
    rows = []
    if D is None:
        autoregressive(T, prompts[0], 16)
        ts = [autoregressive(T, p, a.new) for p in prompts]
        rows.append(dict(base, ms_per_tok=1e3 * sum(ts) / (a.np * a.new)))
        print("RESULT " + json.dumps(rows[-1]), flush=True)
    else:
        speculative(T, D, prompts[0], 16, a.gamma[0])
        for g in a.gamma:
            torch.manual_seed(0)
            R = [speculative(T, D, p, a.new, g) for p in prompts]
            Tt, N, rounds, acc, td, tt = (sum(r[i] for r in R) for i in range(6))
            rows.append(dict(base, gamma=g, ms_per_tok=1e3 * Tt / N, tok_per_round=N / rounds, accept_frac=acc / (rounds * g),
                             draft_ms_per_step=1e3 * td / (rounds * g), target_ms_per_verify=1e3 * tt / rounds))
            print("RESULT " + json.dumps(rows[-1]), flush=True)
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
