"""Acceptance of several drafters against one target (lib.TARGET, set by GLUT_TARGET), per sequence,
with the target run once per batch.

Usage: score_pair.py OUT.json [--sets valbig testbig ...] name=spec [name=spec ...]
spec:  exact            Qwen3-0.6B as released
       dense:CKPT       a joint-trained dense drafter (joint/train.py checkpoint, LoRA merged)
       PATH.pt          a saved lookup drafter (xlib.load_lut)
Writes {target, same_tokenizer, eval: {name: {set: summary}}, per_seq: {name: {set: [alpha]}}}.
"""
import argparse, json, os, sys, time, torch, torch.nn.functional as F
R = os.environ.get("GLUT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R); sys.path.insert(0, f"{R}/joint")
import lib, xlib

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("drafters", nargs="+")
ap.add_argument("--sets", nargs="+", default=["valbig", "testbig", "val2", "test2", "val", "test"])
ap.add_argument("--bs", type=int, default=2)
a = ap.parse_args()
dev, t0 = "cuda", time.time()


def load(spec):
    if spec == "exact":
        return lib.load_draft()
    if spec.startswith("dense:"):
        from common import load_dense, merge_dense
        dft = torch.load(spec[6:], map_location="cpu")["drafter"]
        rank = next((v.shape[0] for n, v in dft.items() if n.endswith(".A")), 0)
        m = load_dense(rank)
        nm = dict(m.named_parameters())
        with torch.no_grad():
            for n, v in dft.items():
                nm[n].copy_(v)
        merge_dense(m)
        return m
    return xlib.load_lut(spec)


from transformers import AutoTokenizer
same_tok = AutoTokenizer.from_pretrained(lib.TARGET).get_vocab() == AutoTokenizer.from_pretrained(lib.DRAFT).get_vocab()
target = lib.load_target().to(dev)
models = {}
for d in a.drafters:
    name, spec = d.split("=", 1)
    models[name] = load(spec).to(dev).eval()
    print("loaded", name, spec, round(time.time() - t0), flush=True)
res = {n: {} for n in models}
per = {n: {} for n in models}
with torch.no_grad():
    for s in a.sets:
        ids = xlib.load_ids(s)
        acc = {n: {"alpha": [], "greedy": [], "kl": []} for n in models}
        for i in range(0, ids.shape[0], a.bs):
            b = ids[i:i + a.bs].to(dev)
            lp = F.log_softmax(target(b).logits.float(), -1)
            p = lp.exp()
            for n, m in models.items():
                lq = F.log_softmax(m(b).logits.float(), -1)
                assert lq.shape == lp.shape, (lq.shape, lp.shape)
                acc[n]["alpha"] += torch.minimum(p, lq.exp()).sum(-1).mean(-1).tolist()
                acc[n]["greedy"] += (lq.argmax(-1) == lp.argmax(-1)).float().mean(-1).tolist()
                acc[n]["kl"] += (p * (lp - lq)).sum(-1).mean(-1).tolist()
                del lq
            del lp, p
        for n in models:
            res[n][s], per[n][s] = xlib.summarize(acc[n]), acc[n]["alpha"]
            r = res[n][s]
            print(f"SCORE {lib.TARGET} {n} {s}: alpha {r['alpha']:.4f} [{r['alpha_lo']:.4f}, {r['alpha_hi']:.4f}] greedy {r['greedy']:.4f} KL {r['kl']:.4f}", flush=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump({"target": lib.TARGET, "same_tokenizer": same_tok, "eval": res, "per_seq": per}, open(a.out, "w"), indent=1)
print("same tokenizer:", same_tok, "| done", round(time.time() - t0), flush=True)
