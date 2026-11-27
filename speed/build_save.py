"""Build the LUT drafter (drafter.py) once and save its state (LUT buffers + norms)."""
import sys, os, time, importlib.util, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib
t0 = time.time()
model = lib.load_draft()
projs = lib.projections(model); names = list(projs)
shapes = {n: (m.in_features, m.out_features) for n, m in projs.items()}
fp16 = sum(2 * d * m for d, m in shapes.values())
calib = torch.load(f"{lib.DATA}/calib_ids.pt")
sp = importlib.util.spec_from_file_location("drafter", sys.argv[1]); dr = importlib.util.module_from_spec(sp); sp.loader.exec_module(dr)
ctx = dict(budget=lib.BUDGET, storage_cap=lib.STORAGE_CAP, names=names, shapes=shapes, load_target=lib.load_target, fp16_bytes=fp16)
for n, spec in dr.build(model, calib, ctx):
    lib.install(model, n, spec)
print("built", time.time() - t0, flush=True)
luts = [model.get_submodule(n) for n in names]
print("bytes_frac", sum(m.bytes_per_token() for m in luts) / fp16)
meta = {n: dict(C=m.C, K=m.K, L=m.L, m=m.m, bits=m.bits, had=m.had) for n, m in zip(names, luts)}
torch.save({"state": model.state_dict(), "meta": meta}, sys.argv[2])
ids, Pt = lib.load_split("test")
print("test", lib.evaluate(model, ids[:8], Pt[:8]), flush=True)
