"""Build and score a drafter. Usage: run_eval.py DRAFTER.py [--outdir DIR]

Builds the drafter from a fresh Qwen3-0.6B using only calibration data, checks that it is
lookup-only (every projection a LUTLinear, no hooks, only RMSNorm weights changed), and
measures bytes per token and validation acceptance rate. With --outdir it also scores the
held-out test split and writes OUTDIR/test.json.
"""
import sys, json, time, argparse, importlib.util, hashlib, traceback
import torch, torch.nn as nn
import lib

ap = argparse.ArgumentParser()
ap.add_argument("drafter")
ap.add_argument("--outdir", default=None)
args = ap.parse_args()

t0 = time.time()
model = lib.load_draft()
projs = lib.projections(model)
names = list(projs)
shapes = {n: (m.in_features, m.out_features) for n, m in projs.items()}
fp16 = sum(2 * d * m for d, m in shapes.values())
wcount = fp16 // 2

def fingerprint(model):
    h = {}
    for n, p in model.named_parameters():
        if ".layers." in n and any(n.endswith(f"{x}.weight") for x in projs_set):
            continue
        if "norm" in n:
            continue
        h[n] = hashlib.sha1(p.detach().float().numpy().tobytes()).hexdigest()
    return h
projs_set = set(n.rsplit(".", 1)[0] + "." + n.rsplit(".", 1)[1] for n in names)
before = fingerprint(model)
del projs   # memory: holding the original nn.Linear modules keeps all 1.76 GB of fp32 projection weights alive

calib = torch.load(f"{lib.DATA}/calib_ids.pt")
spec_ = importlib.util.spec_from_file_location("drafter", args.drafter)
drafter = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(drafter)

import os
_hold = os.path.join(lib.DATA, "hold_target_probs.pt")
def _cached_target():
    P = torch.load(_hold)                                   # [n_hold_seq, 256, V] fp16, from the real Qwen3-1.7B
    class _T(nn.Module):
        def forward(self, input_ids, use_cache=False):
            i = next(k for k in range(P.shape[0]) if torch.equal(calib[60 + k:61 + k], input_ids))
            class _O: pass
            o = _O(); o.logits = P[i:i + 1].float().clamp(min=1e-30).log(); return o
    return _T()
ctx = dict(budget=lib.BUDGET, storage_cap=lib.STORAGE_CAP, names=names, shapes=shapes,
           load_target=_cached_target if os.path.exists(_hold) else lib.load_target, fp16_bytes=fp16)
installed = set()
for name, spec in drafter.build(model, calib, ctx):
    assert name in shapes and name not in installed, f"bad or duplicate name {name}"
    lib.install(model, name, spec)
    installed.add(name)
t_build = time.time() - t0

# ---- rule checks ----
missing = set(names) - installed
assert not missing, f"{len(missing)} projections not replaced, e.g. {sorted(missing)[:3]}"
for n, m in model.named_modules():
    assert not m._forward_hooks and not m._forward_pre_hooks, f"hook found on {n}"
    assert "forward" not in m.__dict__, f"forward monkeypatched on {n}"
    if n in shapes:
        assert type(m) is lib.LUTLinear, f"{n} is {type(m)}"
assert nn.modules.module._global_forward_hooks == {} and nn.modules.module._global_forward_pre_hooks == {}
after = fingerprint(model)
changed = [k for k in before if before[k] != after.get(k)]
assert not changed, f"non-norm parameters changed: {changed[:3]}"
assert set(after) == set(before), "parameter set changed"

luts = [model.get_submodule(n) for n in names]
bytes_frac = sum(m.bytes_per_token() for m in luts) / fp16
storage = sum(m.storage_entries() for m in luts) / wcount
assert storage <= lib.STORAGE_CAP + 1e-9, f"storage {storage:.2f}x > cap {lib.STORAGE_CAP}"
over = bytes_frac > lib.BUDGET + 1e-9

ids, Pt = lib.load_split("val")
t1 = time.time()
res = lib.evaluate(model, ids, Pt)
out = dict(valid=not over, bytes_frac=round(bytes_frac, 4), storage_x=round(storage, 3),
           val_alpha=round(res["alpha"], 4), val_greedy=round(res["greedy"], 4),
           val_kl=round(res["kl_target"], 4), build_s=round(t_build), eval_s=round(time.time() - t1),
           Ls=sorted({m.L for m in luts}), Ks=sorted({m.K for m in luts}), bits=sorted({m.bits for m in luts}))
if over:
    out["error"] = f"over budget: {bytes_frac:.4f} > {lib.BUDGET}"
print("RESULT " + json.dumps(out), flush=True)

if args.outdir:
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(out, open(f"{args.outdir}/val.json", "w"))
if args.outdir and not over and os.environ.get("GLUT_TEST") == "1":
    ids, Pt = lib.load_split("test")
    tr = lib.evaluate(model, ids, Pt)
    with open(f"{args.outdir}/test.json", "w") as f:
        json.dump({k: round(v, 4) for k, v in tr.items()}, f)
    print("TEST_DONE", flush=True)
