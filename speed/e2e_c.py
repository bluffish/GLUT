"""End-to-end speculative sampling with the whole decode loop in C (decode.c), wall clock.
The target alone runs on the same C code, so the comparison has no framework cost on either side.

Drafters (lib.DRAFT, Qwen3-0.6B unless GLUT_DRAFT is set): none | exact | q4 | q2 | lut (first lookup kernel) | lut2 (second kernel,
--mode float|int) | stub (every projection returns zeros). --head pq:FILE uses the lookup output head.
--target picks the target model (any Qwen3 with the same vocabulary).
--check compares the C forward with the Hugging Face forward on one sequence before timing.

Usage: THREADS=8 python speed/e2e_c.py --drafter lut2 --mode int --lut runs/tail14.pt \
           --head pq:runs/vocab/head_tail14_L2.pt --k 1024 --gamma 1 2 3
"""
import argparse, gc, json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib, xlib, cdec
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--target", default=lib.TARGET)
ap.add_argument("--drafter", default="none", choices=["none", "exact", "q4", "q2", "lut", "lut2", "stub"])
ap.add_argument("--lut", default=None)
ap.add_argument("--mode", default="float", choices=["float", "int"])
ap.add_argument("--head", default="bf16")
ap.add_argument("--k", type=int, default=1024)
ap.add_argument("--gamma", type=int, nargs="+", default=[1])
ap.add_argument("--np", type=int, default=32)
ap.add_argument("--new", type=int, default=128)
ap.add_argument("--prompts", default="testbig")
ap.add_argument("--pf", type=int, default=4)
ap.add_argument("--check", action="store_true")
ap.add_argument("--out", default="speed/e2e_c.jsonl")
ap.add_argument("--tag", default="")
a = ap.parse_args()
PROMPT = 128
torch.set_num_threads(int(os.environ.get("THREADS", "8")))


@torch.no_grad()
def check(name, cm, hf, ids, ref=None):
    """C forward against the Hugging Face forward (float32, same weights) on one sequence."""
    lc = cm.logits(ids)
    lh = hf(ids[None].long()).logits[0].float()
    pc, ph = lc.softmax(-1), lh.softmax(-1)
    row = dict(max_abs_logit_diff=(lc - lh).abs().max().item(), mean_tv=0.5 * (pc - ph).abs().sum(-1).mean().item(),
               top1_agree=(lc.argmax(-1) == lh.argmax(-1)).float().mean().item())
    if ref is not None:      # acceptance of each against the target's distribution
        row["alpha_c"] = torch.minimum(pc, ref).sum(-1).mean().item()
        row["alpha_hf"] = torch.minimum(ph, ref).sum(-1).mean().item()
    print(f"CHECK {name} " + json.dumps({k: round(v, 5) for k, v in row.items()}), flush=True)
    return pc


ids = xlib.load_ids(a.prompts)
prompts = [ids[i, :PROMPT] for i in range(a.np)]
t0 = time.time()
hf = AutoModelForCausalLM.from_pretrained(a.target, dtype=torch.float32).eval()
target = cdec.CModel(hf, "bf16", max_T=PROMPT + a.new + 64)
pt = check("target", target, hf, ids[0, :96]) if a.check else None
del hf; gc.collect()
print(f"target {a.target} ready ({time.time() - t0:.0f}s)", flush=True)

base = dict(engine="c", target=a.target, draft_model=lib.DRAFT, drafter=a.drafter, lut=a.lut, mode=a.mode, head=a.head, k=a.k, n_prompts=a.np,
            new_tokens=a.new, tag=a.tag, threads=os.environ.get("THREADS", "8"))
rows = []
if a.drafter == "none":
    cdec.generate(target, prompts[0], 16)
    S = [cdec.generate(target, p, a.new, seed=i)[0] for i, p in enumerate(prompts)]
    rows.append(dict(base, ms_per_tok=1e3 * sum(s[0] for s in S) / sum(s[3] for s in S), tokens=int(sum(s[3] for s in S))))
else:
    if a.drafter in ("lut", "lut2"):
        dh = xlib.load_lut(a.lut)
        kind = "lut" if a.drafter == "lut" else ("lut2i" if a.mode == "int" else "lut2f")
    else:
        dh = lib.load_draft(torch.float32)
        kind = {"exact": "bf16", "q4": "q4", "q2": "q2", "stub": "zero"}[a.drafter]
    head = torch.load(a.head[3:]) if a.head.startswith("pq:") else None
    draft = cdec.CModel(dh, kind, head=head, k=a.k, pf=a.pf, max_T=PROMPT + a.new + 64)
    if a.check and a.drafter != "stub":
        check("drafter", draft, dh, ids[0, :96], ref=pt)
    del dh; gc.collect()
    cdec.speculative(target, draft, prompts[0], 16, a.gamma[0])
    for g in a.gamma:
        S = [cdec.speculative(target, draft, p, a.new, g, seed=i)[0] for i, p in enumerate(prompts)]
        T, td, tv, N, rounds, acc, steps = (sum(s[i] for s in S) for i in range(7))
        rows.append(dict(base, gamma=g, ms_per_tok=1e3 * T / N, tokens=int(N), tok_per_round=N / rounds, accept_frac=acc / steps,
                         draft_ms_per_step=1e3 * td / steps, target_ms_per_verify=1e3 * tv / rounds))
        print("RESULT " + json.dumps(rows[-1]), flush=True)
with open(a.out, "a") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
if a.drafter == "none":
    print("RESULT " + json.dumps(rows[-1]), flush=True)
