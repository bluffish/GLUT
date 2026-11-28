"""Build the lookup drafter from base Qwen3-0.6B weights with drafter.py and save it.
Usage: xbuild.py OUT.pt [N_MORE] [pow2]
N_MORE extra calibration sequences (data/more_ids.pt, from xlib.build_data) are passed as
ctx['more_ids']; 0 (default) uses only prepare.py's 60 + 4 calibration sequences.
pow2: quantize every table with power-of-two steps (the format of the integer kernel,
speed/kernels2.c lut2_fwd) as it is installed, so that later layers are calibrated on it."""
import sys, os, time, json, importlib.util, resource, torch
import lib, xlib

out, n_more = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
pow2 = len(sys.argv) > 3 and sys.argv[3] == "pow2"
t0 = time.time()
model = lib.load_draft()
projs = lib.projections(model)
names = list(projs)
shapes = {n: (m.in_features, m.out_features) for n, m in projs.items()}
fp16 = sum(2 * d * m for d, m in shapes.values())
calib = torch.load(f"{lib.DATA}/calib_ids.pt")
sp = importlib.util.spec_from_file_location("drafter", f"{lib.ROOT}/drafter.py")
dr = importlib.util.module_from_spec(sp)
sp.loader.exec_module(dr)
dr.TGT_GUARD_S = 10 ** 9   # always pick the output temperature against the target
rep = {"perm": [], "dscale": []}   # per layer: the free reparametrization of the MLP intermediate dimension
_choose = dr.choose_perm


def _record(X, W, *a, **k):
    out = _choose(X, W, *a, **k)
    rep["perm"].append(out[0])
    rep["dscale"].append(out[1])
    return out


dr.choose_perm = _record
ctx = dict(budget=lib.BUDGET, storage_cap=lib.STORAGE_CAP, names=names, shapes=shapes,
           load_target=lib.load_target, fp16_bytes=fp16)
if n_more:
    ctx["more_ids"] = xlib.load_ids("more")[:n_more].clone()
    dr.NMORE = n_more
for n, spec in dr.build(model, calib, ctx):
    mod = lib.install(model, n, spec)
    if pow2:
        q, s_, r_, mid = xlib.quant_parts(spec["T"].float(), True)
        mod.Tq.copy_(q.to(torch.int8))
        mod.s.copy_(s_)
        mod.r.copy_(r_)
        mod.bias.add_(mid.sum(0))
build_s = time.time() - t0
assert len(rep['perm']) == len(model.model.layers)
xlib.save_lut(model, out, reparam=rep)
res = dict(out=out, n_more=n_more, pow2=pow2, build_s=round(build_s), bytes_frac=round(xlib.bytes_frac(model), 4),
           peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1))
for split in ("val", "test"):
    ids, Pt = lib.load_split(split)
    res.update({f"{split}_{k}": round(v, 4) for k, v in lib.evaluate(model, ids, Pt).items()})
print("BUILD " + json.dumps(res), flush=True)
json.dump(res, open(os.path.splitext(out)[0] + ".json", "w"), indent=1)
