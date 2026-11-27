"""More training data for joint training (GPU). New wikitext-103 train chunks after the 576 used so far
(calib 64 + extra 128 + extra2 384; extra2 started at 192*SEQ in train[:20000] text).
Writes feat/cache/{name}_target.pt (ids, top-32 tp/ti) and {name}_ml.pt (3-layer features)."""
import sys, os, time, torch, torch.nn.functional as F
R = os.environ.get("GLUT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R); os.chdir(R)
import lib
from datasets import load_dataset
from transformers import AutoTokenizer
SEQ = 256; N = int(os.environ.get("NBIG", "4608")); NAME = os.environ.get("NAME", "extra3")
LAYERS = (3, 15, 26); DEV = "cuda"; OUT = f"{R}/feat/cache"; t0 = time.time()
tok = AutoTokenizer.from_pretrained(lib.DRAFT)
ref = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:20000]")
ref_ids = tok("\n".join(t for t in ref["text"] if len(t) > 200), return_tensors="pt").input_ids[0]
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:80000]")
ids = tok("\n".join(t for t in ds["text"] if len(t) > 200), return_tensors="pt").input_ids[0]
start = 576 * SEQ + 8 * SEQ                      # small gap after the last used chunk
assert torch.equal(ids[:start - 4 * SEQ], ref_ids[:start - 4 * SEQ]), "prefix mismatch"
assert ids.numel() >= start + N * SEQ, (ids.numel(), start + N * SEQ)
ids = ids[start:start + N * SEQ].view(N, SEQ).clone()
print("ids", ids.shape, round(time.time() - t0), flush=True)
tgt = lib.load_target(torch.bfloat16).to(DEV)
H = torch.empty(N, SEQ, 3, 2048, dtype=torch.float16); TP = torch.empty(N, SEQ, 32, dtype=torch.float16); TI = torch.empty(N, SEQ, 32, dtype=torch.int32)
with torch.no_grad():
    for i in range(0, N, 32):
        o = tgt(input_ids=ids[i:i + 32].to(DEV), output_hidden_states=True)
        v, j = F.softmax(o.logits.float(), -1).topk(32, -1)
        TP[i:i + 32] = v.half().cpu(); TI[i:i + 32] = j.int().cpu()
        H[i:i + 32] = torch.stack([o.hidden_states[k] for k in LAYERS], 2).clamp(-65000, 65000).half().cpu()
torch.save({"ids": ids, "tp": TP, "ti": TI}, f"{OUT}/{NAME}_target.pt")
torch.save(H, f"{OUT}/{NAME}_ml.pt"); print("done", round(time.time() - t0), flush=True)
