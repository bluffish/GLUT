"""Acceptance of each drafter against a chosen target on the 128 held-out sequences (CPU, float32).
alpha = mean over tokens of sum_v min(p_target, q_draft), with 95% bootstrap intervals over sequences.
Usage: python speed/alpha_targets.py --target Qwen/Qwen3-4B --out runs/alpha_4b.json
       python speed/alpha_targets.py --target Qwen/Qwen3-8B --drafts Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B \
           --luts runs/tail14.pt Qwen/Qwen3-1.7B=runs/lut17.pt"""
import argparse, json, os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib, xlib
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--target", default=lib.TARGET)
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--out", default="runs/alpha_targets.json")
ap.add_argument("--luts", nargs="*", default=["runs/base572p2.pt", "runs/tail14.pt"],
                help="lookup drafter files; MODEL=FILE for a drafter model other than the first of --drafts")
ap.add_argument("--drafts", nargs="*", default=[lib.DRAFT], help="drafter models; exact and 4-bit are scored for each")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("THREADS", "16")))
ids = xlib.load_ids("testbig")[:a.n]
target = AutoModelForCausalLM.from_pretrained(a.target, dtype=torch.float32).eval()
drafters = {}
for D in a.drafts:
    lib.DRAFT = D                                     # lib.load_draft and xlib.load_lut read it at call time
    sfx = "" if D == a.drafts[0] else "@" + D.split("-")[-1]
    drafters["exact" + sfx] = lib.load_draft()
    rtn = lib.load_draft()
    for m in lib.projections(rtn).values():           # 4-bit round-to-nearest, groups of 128 (as baselines.py)
        W = m.weight.data
        Wg = W.view(W.shape[0], -1, 128)
        mn, mx = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
        st = (mx - mn).clamp(min=1e-8) / 15
        m.weight.data.copy_(((Wg - mn) / st).round().clamp(0, 15).mul(st).add(mn).view_as(W))
    drafters["rtn4" + sfx] = rtn
for p in a.luts:
    lib.DRAFT, p = p.split("=", 1) if "=" in p else (a.drafts[0], p)
    drafters[os.path.splitext(os.path.basename(p))[0]] = xlib.load_lut(p)
per = {k: [] for k in drafters}
t0 = time.time()
with torch.no_grad():
    for i in range(0, ids.shape[0], 4):
        b = ids[i:i + 4]
        p = F.softmax(target(b).logits.float(), -1)
        for k, m in drafters.items():
            q = F.softmax(m(b).logits.float(), -1)
            per[k] += torch.minimum(p, q).sum(-1).mean(-1).tolist()
        print(f"{i + 4}/{ids.shape[0]} ({time.time() - t0:.0f}s) " + " ".join(f"{k} {sum(v) / len(v):.4f}" for k, v in per.items()), flush=True)
res = {"target": a.target, "n_seq": ids.shape[0], "alpha": {}, "per_seq": per}
for k, v in per.items():
    mean, lo, hi = xlib.bootstrap(v)
    res["alpha"][k] = [round(mean, 4), round(lo, 4), round(hi, 4)]
    print(f"ALPHA {a.target} {k}: {mean:.4f} [{lo:.4f}, {hi:.4f}]", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
