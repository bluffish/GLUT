"""Does a gain measured on wikitext hold on the text speculative decoding actually runs on?

In deployment the drafter is scored on the target's own samples, not on human text. This takes the
first 128 tokens of held-out wikitext sequences, lets the target (Qwen3-1.7B) sample 128 more tokens
at temperature 1, and measures teacher-forced acceptance on those 128 generated positions, next to
acceptance on the same positions of the original wikitext sequences. CPU only.

Usage: python qat/gen_check.py OUT.json exact runs/base572p2.pt runs/tail14.pt [--n 64]
"""
import argparse, json, os, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib, xlib

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("drafters", nargs="+")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--set", default="testbig")
a = ap.parse_args()
torch.manual_seed(0)
P = 128
target = lib.load_target()
wiki = xlib.load_ids(a.set)[:a.n]
gen_path = f"{lib.DATA}/gen_{a.set}_{a.n}.pt"
if os.path.exists(gen_path):
    gen = torch.load(gen_path)
else:
    with torch.no_grad():
        gen = torch.cat([target.generate(wiki[i:i + 16, :P], attention_mask=torch.ones(min(16, a.n - i), P, dtype=torch.long),
                                         do_sample=True, temperature=1.0, top_k=0, top_p=1.0, min_new_tokens=P, max_new_tokens=P,
                                         pad_token_id=0) for i in range(0, a.n, 16)])
    torch.save(gen, gen_path)
print("generated", tuple(gen.shape), flush=True)


@torch.no_grad()
def probs(ids):
    return [F.softmax(target(ids[i:i + 4]).logits[:, P - 1:-1].float(), -1) for i in range(0, ids.shape[0], 4)]


@torch.no_grad()
def alpha(model, ids, pt):
    out = []
    for j, i in enumerate(range(0, ids.shape[0], 4)):
        q = F.softmax(model(ids[i:i + 4]).logits[:, P - 1:-1].float(), -1)
        out += torch.minimum(pt[j], q).sum(-1).mean(-1).tolist()
    return out


sets = {"wikitext": wiki, "generated": gen}
pts = {k: probs(v) for k, v in sets.items()}
res = {}
for d in a.drafters:
    tag = "exact" if d == "exact" else os.path.splitext(os.path.basename(d))[0]
    model = lib.load_draft() if d == "exact" else xlib.load_lut(d)
    res[tag] = {k: alpha(model, v, pts[k]) for k, v in sets.items()}
    print(tag, {k: round(sum(v) / len(v), 4) for k, v in res[tag].items()}, flush=True)
    json.dump(res, open(a.out, "w"))
    del model
tags = list(res)
for k in sets:
    for t in tags[1:]:
        if tags[-1] != t or len(tags) < 3:
            continue
        d = [x - y for x, y in zip(res[tags[-1]][k], res[tags[-2]][k])]
        m, lo, hi = xlib.bootstrap(d)
        print(f"{tags[-1]} - {tags[-2]} on {k}: {m:.4f} [{lo:.4f}, {hi:.4f}]", flush=True)
