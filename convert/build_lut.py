"""Convert the joint-trained dense drafter (joint run d_j0: LoRA merged into the projections,
trained RMSNorms, no feature injection) to lookup tables with a drafter build file, check it
is lookup-only and within budget, and save lut.pt.
Usage: build_lut.py DRAFTER.py OUTDIR   ->  prints 'CONVERT {json}'
POW2=1 quantizes every int8 table with power-of-two steps as it is installed (the format of the integer
kernel, speed/kernels2.c lut2_fwd), so that later layers are calibrated on it, as xbuild.py does.
BASE=1 converts the released weights of lib.DRAFT (GLUT_DRAFT) instead of d_j0.
"""
import sys, os, json, time, hashlib, importlib.util, torch, torch.nn as nn
R = os.environ.get("GLUT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, f"{R}/joint"); sys.path.insert(0, R)
from common import load_dense, merge_dense, CACHE
import lib, xlib
POW2 = os.environ.get("POW2", "0") == "1"
SEED = int(os.environ.get("SEED", "0")); torch.manual_seed(SEED)
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
ART, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True); t0 = time.time()
BUILD_LIMIT = int(os.environ.get("BUILD_LIMIT", "3600"))
NOLIMIT = os.environ.get("NOLIMIT") == "1"   # skip the course's byte-budget and storage checks (table-shape sweeps)
def fail(msg): print("CONVERT", json.dumps({"valid": False, "reason": msg}), flush=True); sys.exit(0)

if os.environ.get("BASE") == "1":     # the released weights of lib.DRAFT (GLUT_DRAFT), e.g. Qwen/Qwen3-1.7B
    model = load_dense(0)
else:
    ck = torch.load(f"{R}/joint/runs/d_j0/ckpt.pt", map_location="cpu"); dft = ck["drafter"]
    rank = next((v.shape[0] for n, v in dft.items() if n.endswith(".A")), 0)
    model = load_dense(rank); nm = dict(model.named_parameters())
    with torch.no_grad():
        for n, v in dft.items(): nm[n].copy_(v)
    merge_dense(model); del ck, dft
for p in model.parameters(): p.requires_grad_(False)

projs = lib.projections(model); names = list(projs)
shapes = {n: (m.in_features, m.out_features) for n, m in projs.items()}
fp16 = sum(2 * d * m for d, m in shapes.values()); wcount = fp16 // 2
def fingerprint():
    return {n: hashlib.sha1(p.detach().float().numpy().tobytes()).hexdigest() for n, p in model.named_parameters()
            if "norm" not in n and n.rsplit(".", 1)[0] not in shapes}
before = fingerprint()

calib = torch.load(f"{lib.DATA}/calib_ids.pt")
more = torch.cat([torch.load(f"{CACHE}/{s}_target.pt", mmap=True)["ids"] for s in ("extra", "extra2")])
ctx = dict(budget=lib.BUDGET, storage_cap=lib.STORAGE_CAP, names=names, shapes=shapes, load_target=lib.load_target,
           fp16_bytes=fp16, more_ids=more.clone(), time_limit_s=BUILD_LIMIT - 300)
try:
    sp = importlib.util.spec_from_file_location("drafter", ART); dr = importlib.util.module_from_spec(sp); sp.loader.exec_module(dr)
    installed = set()
    for n, spec in dr.build(model, calib, ctx):
        if n not in shapes or n in installed: fail(f"bad or duplicate name {n}")
        mod = lib.install(model, n, spec); installed.add(n)
        if POW2 and mod.bits == 8:
            q, s_, r_, mid = xlib.quant_parts(spec["T"].float(), True)
            mod.Tq.copy_(q.to(torch.int8)); mod.s.copy_(s_); mod.r.copy_(r_)
            if mod.bias is None: mod.register_buffer("bias", mid.sum(0))
            else: mod.bias.add_(mid.sum(0))
except SystemExit: raise
except Exception as e:
    import traceback; traceback.print_exc(); fail(f"build raised {type(e).__name__}: {e}"[:300])
t_build = time.time() - t0
print("built", round(t_build), flush=True)

missing = set(names) - installed
if missing: fail(f"{len(missing)} projections not replaced, e.g. {sorted(missing)[:3]}")
for n, m in model.named_modules():
    if m._forward_hooks or m._forward_pre_hooks: fail(f"hook found on {n}")
    if "forward" in m.__dict__: fail(f"forward monkeypatched on {n}")
    if n in shapes and type(m) is not lib.LUTLinear: fail(f"{n} is {type(m).__name__}")
if nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks: fail("global hook")
after = fingerprint()
if set(after) != set(before): fail("parameter set changed")
ch = [k for k in before if before[k] != after[k]]
if ch: fail(f"non-norm parameters changed: {ch[:3]}")
luts = [model.get_submodule(n) for n in names]
bytes_frac = sum(m.bytes_per_token() for m in luts) / fp16
storage = sum(m.storage_entries() for m in luts) / wcount
if not NOLIMIT and storage > lib.STORAGE_CAP + 1e-9: fail(f"storage {storage:.2f}x > cap {lib.STORAGE_CAP}")
if not NOLIMIT and bytes_frac > lib.BUDGET + 1e-9: fail(f"over budget: bytes_frac {bytes_frac:.4f} > {lib.BUDGET}")
if t_build > BUILD_LIMIT: fail(f"build took {t_build:.0f} s > {BUILD_LIMIT} s")
meta = {n: dict(C=m.C, K=m.K, L=m.L, m=m.m, bits=m.bits, had=m.had) for n, m in zip(names, luts)}
torch.save({"state": model.state_dict(), "meta": meta}, f"{OUT}/lut.pt")
print("CONVERT", json.dumps(dict(valid=True, bytes_frac=round(bytes_frac, 4), storage_x=round(storage, 3), build_s=round(t_build),
      Ls=sorted({m.L for m in luts}), Ks=sorted({m.K for m in luts}), bits=sorted({m.bits for m in luts}))), flush=True)
