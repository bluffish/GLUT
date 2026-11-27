"""Build the drafters on CPU and save them for the GPU speed benchmark.
Usage: build_drafters.py lut|gptq OUT.pt"""
import sys, os, time, importlib.util, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib

kind, out = sys.argv[1], sys.argv[2]
t0 = time.time()
if kind == "lut":
    model = lib.load_draft()
    names = list(lib.projections(model))
    shapes = {n: (m.in_features, m.out_features) for n, m in lib.projections(model).items()}
    fp16 = sum(2 * d * m for d, m in shapes.values())
    calib = torch.load(f"{lib.DATA}/calib_ids.pt")
    sp = importlib.util.spec_from_file_location("drafter", os.path.join(lib.ROOT, "drafter.py"))
    dr = importlib.util.module_from_spec(sp); sp.loader.exec_module(dr)
    ctx = dict(budget=lib.BUDGET, storage_cap=lib.STORAGE_CAP, names=names, shapes=shapes,
               load_target=lib.load_target, fp16_bytes=fp16)
    for name, spec in dr.build(model, calib, ctx):
        lib.install(model, name, spec)
    torch.save(model.state_dict(), out)
    # module layout for reloading: name -> (C, K, L, m, bits, had, has_bias, has_in_scale)
    meta = {n: (m.C, m.K, m.L, m.m, m.bits, m.had, m.bias is not None, m.in_scale is not None)
            for n, m in model.named_modules() if isinstance(m, lib.LUTLinear)}
    torch.save(meta, out + ".meta")
else:
    import gptq
    holder = {}
    orig = lib.load_draft
    def ld(*a, **k):
        holder["m"] = orig(*a, **k); return holder["m"]
    lib.load_draft = ld
    lib.evaluate = lambda *a, **k: {}
    gptq.run(2, int(os.environ.get("G", "128")))
    torch.save(holder["m"].state_dict(), out)
print(f"saved {out} in {time.time() - t0:.0f}s", flush=True)
