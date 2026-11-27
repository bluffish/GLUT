"""Reference drafters (not LUT): exact bf16-equivalent and RTN weight quantization."""
import json, torch, lib

def rtn(W, bits, g):
    Wg = W.view(W.shape[0], -1, g); mn, mx = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
    q = 2 ** bits - 1; s = (mx - mn).clamp(min=1e-8) / q
    return ((Wg - mn) / s).round().clamp(0, q).mul(s).add(mn).view_as(W)

model = lib.load_draft()
projs = lib.projections(model)
orig = {n: m.weight.data.clone() for n, m in projs.items()}
out = {}
for tag, bits, g in [("exact fp16", None, None), ("W4 g128 RTN", 4, 128),
                     ("W3 g128 RTN", 3, 128), ("W2 g64 RTN", 2, 64)]:
    for n, m in projs.items():
        m.weight.data.copy_(orig[n] if bits is None else rtn(orig[n], bits, g))
    frac = 1.0 if bits is None else bits / 16 + 2 / g
    r = {"bytes_frac": round(frac, 4)}
    for split in ("val", "test"):
        ids, Pt = lib.load_split(split)
        r.update({f"{split}_{k}": round(v, 4) for k, v in lib.evaluate(model, ids, Pt).items()})
    out[tag] = r
    print(tag, json.dumps(r), flush=True)
json.dump(out, open(f"{lib.ROOT}/baselines.json", "w"), indent=1)
