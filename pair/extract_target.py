"""Target top-k probabilities for joint training against another target (lib.TARGET, set by GLUT_TARGET).

Reads the token ids of each split from SRC, a feat/cache directory built for the original target, and
writes {split}_target.pt = {ids, tp, ti} into GLUT_ROOT/feat/cache: the top 256 probabilities for
val2/test2 and the top 32 otherwise, as feat/extract*.py and joint/extract_big.py do.
Usage: extract_target.py SRC [split ...]
"""
import os, sys, time, torch, torch.nn.functional as F
R = os.environ.get("GLUT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R)
import lib

SRC, OUT, DEV = sys.argv[1], f"{R}/feat/cache", "cuda"
splits = sys.argv[2:] or ["calib", "extra", "extra2", "extra3", "val2", "test2", "val", "test"]
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
tgt = lib.load_target(torch.bfloat16).to(DEV)
print("target", lib.TARGET, round(time.time() - t0), flush=True)
with torch.no_grad():
    for s in splits:
        dst = f"{OUT}/{s}_target.pt"
        if os.path.exists(dst):
            continue
        ids = torch.load(f"{SRC}/{s}_target.pt", mmap=True)["ids"].clone()
        k = 256 if s in ("val2", "test2") else 32
        TP = torch.empty(*ids.shape, k, dtype=torch.float16)
        TI = torch.empty(*ids.shape, k, dtype=torch.int32)
        for i in range(0, ids.shape[0], 16):
            p = F.softmax(tgt(input_ids=ids[i:i + 16].to(DEV)).logits.float(), -1)
            v, j = p.topk(k, -1)
            TP[i:i + 16], TI[i:i + 16] = v.half().cpu(), j.int().cpu()
        torch.save({"ids": ids, "tp": TP, "ti": TI}, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
        print("target", s, tuple(ids.shape), k, round(time.time() - t0), flush=True)
