"""Where the time of one draft step goes, with the fused decoder (speed/decode.c).

For each drafter and thread count: the cost of an empty OpenMP parallel region, and per draft step the
whole wall time, the C call, the stages inside it (lookup projections, bf16 projections, attention,
norms/RoPE/residuals, output head) and the Python side (building q over the vocabulary and sampling).
The drafter decodes from a 128-token prompt, one token per step, like the draft loop of speed/e2e3.py.

Usage: prof.py --drafter lut:runs/q_pow2/lut.pt --head pq:runs/vocab/head_lut_L2.pt --threads 1 4 8 16
"""
import argparse, json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import xlib, fused
from e2e3 import load_drafter, Draft, sample

ap = argparse.ArgumentParser()
ap.add_argument("--drafter", default="exact")
ap.add_argument("--head", default="bf16")
ap.add_argument("--k", type=int, default=1024)
ap.add_argument("--threads", type=int, nargs="+", default=[8])
ap.add_argument("--steps", type=int, default=128)
ap.add_argument("--tag", default="")
a = ap.parse_args()

prompt = xlib.load_ids("testbig")[0, :128]
D = Draft(load_drafter(a.drafter), a.head, a.k)
f = D.f


@torch.no_grad()
def run(steps):
    f.reset(); f.forward(prompt[:-1]); tok = [int(prompt[-1])]
    fused.prof(reset=True)          # stages count the draft steps only, not the prompt
    tc = tp = 0.0
    for _ in range(steps):
        t0 = time.perf_counter()
        out = f.forward(tok)
        t1 = time.perf_counter()
        if f.pq:                    # as Draft.step: sample from the shortlist
            idx, lg = out
            p = lg.softmax(-1); tok = [int(idx[sample(p)])]
        else:
            tok = [sample(out.softmax(-1))]
        t2 = time.perf_counter()
        tc += t1 - t0; tp += t2 - t1
    return tc, tp


for T in a.threads:
    fused.set_threads(T); torch.set_num_threads(T)
    omp = fused._lib.dec_omp_overhead(2000)
    run(16)
    tc, tp = run(a.steps)
    p = fused.prof(reset=True)
    n = a.steps
    ms = {k: round(1e3 * v / n, 3) for k, v in p.items() if k not in ("calls",)}
    ms["other_c"] = round(ms["total"] - sum(ms[k] for k in ("lut", "bf16", "attn", "misc", "head")), 3)
    row = dict(tag=a.tag, drafter=a.drafter, head=a.head, threads=T, omp_region_us=round(1e6 * omp, 2),
               step_ms=round(1e3 * (tc + tp) / n, 3), c_call_ms=round(1e3 * tc / n, 3), python_ms=round(1e3 * tp / n, 3),
               stages_ms=ms)
    print("PROF " + json.dumps(row), flush=True)
