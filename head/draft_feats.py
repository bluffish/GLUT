"""Final post-norm hidden states of a saved LUT drafter on every split cached in feat/cache.
Usage: draft_feats.py LUT_PT OUTDIR  (targets are symlinked from feat/cache)"""
import sys, os, time, torch, torch.nn as nn
R = os.environ.get("GLUT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R); os.chdir(R)
import lib
torch.set_num_threads(int(os.environ.get("THREADS", "16")))
LUT, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True); SRC = f"{R}/feat/cache"; t0 = time.time()
d = lib.load_draft(torch.float32)
ck = torch.load(LUT); st, meta = ck["state"], ck["meta"]
for n, mt in meta.items():
    mod = lib.LUTLinear.__new__(lib.LUTLinear); nn.Module.__init__(mod)
    for k in ("C", "K", "L", "m", "bits"): setattr(mod, k, mt[k])
    mod.had = mt["had"]
    for k in ("P", "Tq", "r", "s", "bias", "in_scale"): setattr(mod, k, st.get(f"{n}.{k}"))
    p, a = n.rsplit(".", 1); setattr(d.get_submodule(p), a, mod)
print("load", d.load_state_dict({k: v for k, v in st.items() if "norm" in k}, strict=False).unexpected_keys, flush=True)
del ck, st
with torch.no_grad():
    for s in ("val2", "test2", "val", "test", "calib", "extra", "extra2"):
        dst = f"{OUT}/{s}_target.pt"
        if not os.path.exists(dst): os.symlink(f"{SRC}/{s}_target.pt", dst)
        ids = torch.load(f"{SRC}/{s}_target.pt", mmap=True)["ids"]
        H = torch.cat([d.model(input_ids=b).last_hidden_state.half() for b in ids.split(4)])
        torch.save({"h": H}, f"{OUT}/{s}_draft.pt"); print("draft", s, tuple(H.shape), round(time.time() - t0), flush=True)
