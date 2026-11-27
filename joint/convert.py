"""Convert a dense joint run (injection + LoRA/norms) to a LUT drafter with joint/drafter_inj.py, injection active during
calibration (both the exact and the converted stream). Usage: convert.py TAG  ->  joint/runs/TAG/lut.pt"""
import sys, os, time, importlib.util, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
TAG = sys.argv[1]; OUT = f"{R}/joint/runs/{TAG}"; t0 = time.time()
ck = torch.load(f"{OUT}/ckpt.pt", map_location="cpu")
POINTS = tuple(ck["points"]); dft = ck["drafter"]
rank = next((v.shape[0] for n, v in dft.items() if n.endswith(".A")), 0)
model = load_dense(rank); nm = dict(model.named_parameters())
with torch.no_grad():
    for n, v in dft.items(): nm[n].copy_(v)
merge_dense(model)
for p in model.parameters(): p.requires_grad_(False)
inj = Inject(POINTS); inj.load_state_dict(ck["inj"])
pq = PQ(torch.load(ck["pq"])["P"])
calib = torch.load(f"{lib.DATA}/calib_ids.pt"); S, T = calib.shape
c = torch.load(f"{CACHE}/calib_mlc_L{pq.L}K{pq.K}.pt")
assert torch.equal(torch.load(f"{CACHE}/calib_target.pt", mmap=True)["ids"], calib)
lag = lag_layout(T, 0); sc, ok = shifted(c, lag)
with torch.no_grad():
    V = torch.cat([inj(pq.decode(sc[i:i + 4].reshape(-1, pq.C)).reshape(sc[i:i + 4].shape[0], T, -1).cpu(),
                       (lag * ok)[None].expand(sc[i:i + 4].shape[0], -1)) for i in range(0, S, 4)], 1)   # P,S,T,1024
print("injection rms", [round(V[i].pow(2).mean().sqrt().item(), 4) for i in range(len(POINTS))], flush=True)

sp = importlib.util.spec_from_file_location("drafter_inj", f"{R}/joint/drafter_inj.py")
dr = importlib.util.module_from_spec(sp); sp.loader.exec_module(dr)
dr.TGT_GUARD_S = 1e9

class Inj:
    points = {l: i for i, l in enumerate(POINTS)}
    @staticmethod
    def add(li, hs):
        out, o = [], 0
        for h in hs:
            out.append(h + V[Inj.points[li], o:o + h.shape[0]].to(h.dtype)); o += h.shape[0]
        assert o == dr.NSEQ, o
        return out
dr.INJ = Inj

hooks = Hooks(model, POINTS)
def final_hidden(base, ids):
    assert torch.equal(ids, calib[dr.NSEQ:dr.NSEQ + ids.shape[0]])
    out = []
    for k, b in enumerate(ids.split(2)):
        s = dr.NSEQ + 2 * k
        hooks.v = V[:, s:s + b.shape[0]]
        out.append(base(input_ids=b, use_cache=False).last_hidden_state.float().reshape(-1, base.norm.weight.numel()))
        hooks.v = None
    return torch.cat(out)
dr.final_hidden = final_hidden

projs = lib.projections(model); names = list(projs)
shapes = {n: (m.in_features, m.out_features) for n, m in projs.items()}
fp16 = sum(2 * d * m for d, m in shapes.values())
ctx = dict(budget=lib.BUDGET, storage_cap=lib.STORAGE_CAP, names=names, shapes=shapes, load_target=lib.load_target, fp16_bytes=fp16)
for n, spec in dr.build(model, calib, ctx):
    lib.install(model, n, spec)
print("built", round(time.time() - t0), flush=True)
luts = [model.get_submodule(n) for n in names]
print("bytes_frac", sum(m.bytes_per_token() for m in luts) / fp16)
meta = {n: dict(C=m.C, K=m.K, L=m.L, m=m.m, bits=m.bits, had=m.had) for n, m in zip(names, luts)}
torch.save({"state": model.state_dict(), "meta": meta}, f"{OUT}/lut.pt")
print("saved", f"{OUT}/lut.pt", flush=True)
