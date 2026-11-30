"""One-time data prep. Calibration from wikitext-103 train, validation
from the validation split, test from the test split. Target probabilities from
Qwen3-1.7B are cached in fp16 for val and test."""
import os, torch, torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer
from lib import DATA, DRAFT, load_target

SEQ = 256
tok = AutoTokenizer.from_pretrained(DRAFT)

def chunks(split, n, skip=0):
    WT = os.environ.get("GLUT_WIKITEXT")   # optional local copy of wikitext-103-raw-v1 (its parquet files)
    if WT:
        ds = load_dataset("parquet", data_files={"train": f"{WT}/train-00000-of-00002.parquet", "validation": f"{WT}/validation-00000-of-00001.parquet", "test": f"{WT}/test-00000-of-00001.parquet"}, split=split)
    else:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    text = "\n".join(t for t in ds["text"] if len(t) > 200)
    ids = tok(text, return_tensors="pt").input_ids[0]
    return ids[skip:skip + n * SEQ].view(n, SEQ).clone()

os.makedirs(DATA, exist_ok=True)
torch.save(chunks("train[:20000]", 64), f"{DATA}/calib_ids.pt")
torch.save(chunks("validation", 8, skip=10000), f"{DATA}/val_ids.pt")
torch.save(chunks("test", 16, skip=10000), f"{DATA}/test_ids.pt")

tgt = load_target()
with torch.no_grad():
    for split in ("val", "test"):
        ids = torch.load(f"{DATA}/{split}_ids.pt")
        P = torch.cat([F.softmax(tgt(b).logits.float(), -1).half() for b in ids.split(2)])
        torch.save(P, f"{DATA}/{split}_target_probs.pt")
        print(split, ids.shape, P.shape, flush=True)
