"""Cache features for target-feature experiments.
target: 1.7B final post-norm hidden (2048, fp16) + top-32 probs; draft: saved LUT drafter post-norm hidden (1024, fp16)."""
import sys, os, time, torch, torch.nn as nn, torch.nn.functional as F
R = os.environ.get("GLUT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R); os.chdir(R)
import lib
OUT = f"{R}/feat/cache"; os.makedirs(OUT, exist_ok=True)
SEQ = 256; NEXTRA = int(os.environ.get("NEXTRA", "128"))

def extra_ids():
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(lib.DRAFT)
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:20000]")
    ids = tok("\n".join(t for t in ds["text"] if len(t) > 200), return_tensors="pt").input_ids[0]
    a = 64 * SEQ
    return ids[a:a + NEXTRA * SEQ].view(NEXTRA, SEQ).clone()

splits = {"calib": torch.load("data/calib_ids.pt"), "val": torch.load("data/val_ids.pt"), "test": torch.load("data/test_ids.pt")}
if NEXTRA: splits["extra"] = extra_ids()
assert torch.equal(splits["extra"][:0], splits["extra"][:0])
t0 = time.time()

with torch.no_grad():
    tgt = lib.load_target(torch.bfloat16)
    for s, ids in splits.items():
        H, TP, TI = [], [], []
        for b in ids.split(4):
            h = tgt.model(input_ids=b).last_hidden_state
            p = F.softmax(tgt.lm_head(h).float(), -1)
            v, i = p.topk(32, -1)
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
    ids, Pt = lib.load_split("val")
    print("val check", lib.evaluate(d, ids, Pt), flush=True)
