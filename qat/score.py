"""Score a saved lookup drafter (or the exact drafter) against the target on every evaluation set,
optionally after re-quantizing its tables. Usage:
  python qat/score.py exact
  python qat/score.py rtn4                                 # baselines.py's 4-bit round-to-nearest, unchanged
  python qat/score.py runs/base572.pt                      # as saved
  python qat/score.py runs/base572.pt --requant pow2 --save runs/base572_pow2.pt
--requant pow2: per-codebook steps rounded to powers of two (the format speed/kernels2.c reads).
--requant shared: one step for every codebook of a projection.
Appends to runs/scores.json, with per-sequence acceptance for paired comparisons."""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib, xlib

ap = argparse.ArgumentParser()
ap.add_argument("drafter")
ap.add_argument("--requant", default="none", choices=["none", "perc", "pow2", "shared"])
ap.add_argument("--save", default=None)
ap.add_argument("--sets", nargs="+", default=["val", "test", "valbig", "testbig"])
ap.add_argument("--out", default="runs/scores.json")
a = ap.parse_args()
dev = "cuda"
target = lib.load_target().to(dev)
if a.drafter == "exact":
    model, tag = lib.load_draft().to(dev).eval(), "exact"
elif a.drafter in ("rtn4", "rtn3", "rtn2"):          # baselines.py round-to-nearest, groups of 128
    bits, g = int(a.drafter[3]), 128
    model, tag = lib.load_draft(), f"W{bits} g{g} RTN"
    for m in lib.projections(model).values():
        W = m.weight.data
        Wg = W.view(W.shape[0], -1, g)
        mn, mx = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
        q = 2 ** bits - 1
        st = (mx - mn).clamp(min=1e-8) / q
        m.weight.data.copy_(((Wg - mn) / st).round().clamp(0, q).mul(st).add(mn).view_as(W))
    model = model.to(dev).eval()
else:
    model = xlib.load_lut(a.drafter)
    tag = os.path.splitext(os.path.basename(a.drafter))[0] + ("" if a.requant == "none" else f"+{a.requant}")
    if a.requant != "none":
        hist = torch.zeros(xlib.EMAX + 1)
        for m in model.modules():
            if isinstance(m, lib.LUTLinear):
                xlib.requant(m, pow2=a.requant != "perc", emax=0 if a.requant == "shared" else xlib.EMAX)
                e = torch.log2(m.s.max() / m.s).round().long().clamp(0, xlib.EMAX)
                hist += torch.bincount(e, minlength=xlib.EMAX + 1).float()
        print("codebooks by shift:", [int(x) for x in hist.tolist()], flush=True)
    if a.save:
        ck = torch.load(a.drafter, map_location="cpu")
        xlib.save_lut(model, a.save, **({"reparam": ck["reparam"]} if "reparam" in ck else {}))
        del ck
    model = model.to(dev)
res, per = xlib.eval_sets(model, target, a.sets, dev)
for s, r in res.items():
    print(f"SCORE {tag} {s}: alpha {r['alpha']:.4f} [{r['alpha_lo']:.4f}, {r['alpha_hi']:.4f}] greedy {r['greedy']:.4f} KL {r['kl']:.4f}", flush=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
allr = json.load(open(a.out)) if os.path.exists(a.out) else {}
allr[tag] = {"eval": res, "per_seq": per}
json.dump(allr, open(a.out, "w"), indent=1)
