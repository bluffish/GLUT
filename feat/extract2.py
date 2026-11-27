"""Cache features for target-feature experiments.
target: 1.7B final post-norm hidden (2048, fp16) + top-32 probs; draft: saved LUT drafter post-norm hidden (1024, fp16)."""
import sys, os, time, torch, torch.nn as nn, torch.nn.functional as F
R = os.environ.get("GLUT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R); os.chdir(R)
import lib
OUT = f"{R}/feat/cache"; os.makedirs(OUT, exist_ok=True)
SEQ = 256; NEXTRA = int(os.environ.get("NEXTRA", "128"))

from datasets import load_dataset
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(lib.DRAFT)
def chunk(split, n, skip):
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    ids = tok("\n".join(t for t in ds["text"] if len(t) > 200), return_tensors="pt").input_ids[0]
    print(split, "tokens", len(ids), flush=True)
    return ids[skip:skip + n * SEQ].view(n, SEQ).clone()
# extra2: next 384 train chunks after calib(64)+extra(128); val2/test2: 48 chunks far from the val/test slices (skip 10000)
splits = {"extra2": chunk("train[:20000]", 384, 192 * SEQ), "val2": chunk("validation", 48, 40000), "test2": chunk("test", 48, 40000)}
t0 = time.time()

with torch.no_grad():
    tgt = lib.load_target(torch.bfloat16)
    for s, ids in splits.items():
        H, TP, TI = [], [], []
        for b in ids.split(4):
            h = tgt.model(input_ids=b).last_hidden_state
            p = F.softmax(tgt.lm_head(h).float(), -1)
            v, i = p.topk(256 if s.endswith('2') and s != 'extra2' else 32, -1)
            H.append(h.half()); TP.append(v.half()); TI.append(i.int())
        torch.save({"h": torch.cat(H), "tp": torch.cat(TP), "ti": torch.cat(TI), "ids": ids}, f"{OUT}/{s}_target.pt")
        print("target", s, ids.shape, round(time.time() - t0), flush=True)
    del tgt

    d = lib.load_draft(torch.float32)
    ck = torch.load("speed/lut_drafter.pt")
    st, meta = ck["state"], ck["meta"]
    for n, mt in meta.items():
        mod = lib.LUTLinear.__new__(lib.LUTLinear); nn.Module.__init__(mod)
        for k in ("C", "K", "L", "m", "bits"): setattr(mod, k, mt[k])
        mod.had = mt["had"]
        for k in ("P", "Tq", "r", "s", "bias", "in_scale"):
            setattr(mod, k, st.get(f"{n}.{k}"))
        p, a = n.rsplit(".", 1); setattr(d.get_submodule(p), a, mod)
    d.load_state_dict({k: v for k, v in st.items() if "norm" in k}, strict=False)
    del ck, st
    for s, ids in splits.items():
        H = torch.cat([d.model(input_ids=b).last_hidden_state.half() for b in ids.split(4)])
        torch.save({"h": H}, f"{OUT}/{s}_draft.pt")
        print("draft", s, round(time.time() - t0), flush=True)

