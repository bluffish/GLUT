"""Does a lookup output head change what the drafter proposes?

For a drafter (exact Qwen3-0.6B, or a saved lookup drafter) and each head configuration (chunk
length L, with or without the hidden-rms rescaling), on held-out sequences:
  recall@k   how often the exact head's top token is in the top-k of the lookup scores
  alpha_k    acceptance against the target when the drafter samples from softmax over the
             shortlist's exact logits (what speculative sampling would see)
  greedy_k   agreement of the shortlist's best token with the target's best token
References: the full exact head (alpha, greedy), and an oracle shortlist (the exact top-k), which
isolates the effect of truncating the proposal to k tokens from the effect of missed tokens.

Usage: python vocab/run.py --drafter exact --drafter runs/base572.pt --out runs/vocab
Saves the head (prototypes, codes, scale) per drafter and L for the CPU kernel.
"""
import argparse, json, os, sys, time
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib, xlib
from vocab import pq

ap = argparse.ArgumentParser()
ap.add_argument("--drafter", action="append", required=True, help="exact, or a lookup drafter file")
ap.add_argument("--eval", default="testbig")
ap.add_argument("--n-eval", type=int, default=128)
ap.add_argument("--Ls", type=int, nargs="+", default=[4, 2])
ap.add_argument("--ks", type=int, nargs="+", default=[16, 64, 256, 1024, 4096])
ap.add_argument("--out", default="runs/vocab")
args = ap.parse_args()
dev = "cuda"
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(0)
target = lib.load_target().to(dev)
ev = xlib.load_ids(args.eval)[:args.n_eval]
cal = torch.load(f"{lib.DATA}/calib_ids.pt")
kmax = max(args.ks)
results = {}


@torch.no_grad()
def hidden(model, ids, bs=4):
    return torch.cat([model.model(input_ids=ids[i:i + bs].to(dev)).last_hidden_state.float().reshape(-1, model.config.hidden_size)
                      for i in range(0, ids.shape[0], bs)])


for spec in args.drafter:
    tag = "exact" if spec == "exact" else os.path.splitext(os.path.basename(spec))[0]
    t0 = time.time()
    model = (lib.load_draft() if spec == "exact" else xlib.load_lut(spec)).to(dev).eval()
    W = model.lm_head.weight.detach().float()
    V, d = W.shape
    scale = hidden(model, cal).pow(2).mean(0).sqrt()            # rms of each hidden dim on calibration text
    heads = {}
    for L in args.Ls:
        for sc in (False, True):
            P, codes = pq.fit_pq(W, L, scale if sc else None)
            name = f"L{L}{'s' if sc else ''}"
            err = ((pq.decode(P, codes) / (scale if sc else 1) - W) * scale).pow(2).sum() / (W * scale).pow(2).sum()
            heads[name] = dict(P=P, codes=codes, scale=scale if sc else None, OH=None, L=L,
                               bytes_per_token=V * (d // L) // 2, rel_err=err.item())
            print(f"[{tag}] head {name}: {V * (d // L) / 2 / 1e6:.1f} MB scanned per token, "
                  f"hidden-weighted relative error {err.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
            if sc:
                torch.save(dict(P=P.cpu(), codes=codes.cpu(), scale=scale.cpu(), L=L), f"{args.out}/head_{tag}_L{L}.pt")
    acc = {"full": dict(alpha=[], greedy=[])}
    for k in args.ks:
        acc[f"oracle@{k}"] = dict(alpha=[], greedy=[])
        for name in heads:
            acc[f"{name}@{k}"] = dict(alpha=[], greedy=[], recall=[], mass=[])
    with torch.no_grad():
        for i in range(ev.shape[0]):
            ids = ev[i:i + 1].to(dev)
            p = F.softmax(target(ids).logits[0].float(), -1)                      # [T, V]
            h = model.model(input_ids=ids).last_hidden_state[0].float()           # [T, d]
            logits = h @ W.T
            q = F.softmax(logits, -1)
            top1 = logits.argmax(-1)
            ptop = p.argmax(-1)
            acc["full"]["alpha"].append(torch.minimum(p, q).sum(-1).mean().item())
            acc["full"]["greedy"].append((top1 == ptop).float().mean().item())

            def shortlist_stats(order, key_fmt, extra):
                for k in args.ks:
                    idx = order[:, :k]
                    lg = logits.gather(1, idx)
                    qk = F.softmax(lg, -1)
                    a = acc[key_fmt.format(k)]
                    a["alpha"].append(torch.minimum(p.gather(1, idx), qk).sum(-1).mean().item())
                    a["greedy"].append((idx.gather(1, lg.argmax(-1, keepdim=True))[:, 0] == ptop).float().mean().item())
                    if extra:
                        a["recall"].append((idx == top1[:, None]).any(-1).float().mean().item())
                        a["mass"].append(q.gather(1, idx).sum(-1).mean().item())

            shortlist_stats(logits.topk(kmax, -1).indices, "oracle@{}", False)
            for name, hd in heads.items():
                if hd["OH"] is None:
                    hd["OH"] = pq.onehot_codes(hd["codes"])
                lut8 = pq.quant_luts(pq.luts(h, hd["P"], hd["scale"]))            # [T, C, K]
                score = lut8.reshape(h.shape[0], -1) @ hd["OH"]                    # integer-valued
                shortlist_stats(score.topk(kmax, -1).indices, name + "@{}", True)
                del lut8, score
            del p, logits, q
    res = {"n_seq": ev.shape[0], "heads": {n: dict(L=h_["L"], mb_per_token=h_["bytes_per_token"] / 1e6, rel_err=h_["rel_err"])
                                             for n, h_ in heads.items()}, "rows": {}, "per_seq": {}}
    for key, a in acc.items():
        row = {}
        for m, v in a.items():
            mean, lo, hi = xlib.bootstrap(v)
            row[m] = round(mean, 4)
            if m == "alpha":
                row["alpha_lo"], row["alpha_hi"] = round(lo, 4), round(hi, 4)
        res["rows"][key] = row
        res["per_seq"][key] = a["alpha"]
        print(f"[{tag}] {key:14s} " + " ".join(f"{m} {v:.4f}" for m, v in row.items()), flush=True)
    results[tag] = res
    json.dump(results, open(f"{args.out}/results.json", "w"), indent=1)
    del model, heads, W
    torch.cuda.empty_cache()
