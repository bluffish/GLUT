"""Fit and score a target-feature head. Usage: eval_head.py HEAD.py --outdir D
Data (cached): Ht = Qwen3-1.7B final post-norm hidden (2048), Hd = LUT drafter final
post-norm hidden (1024), target top-k probs. In speculative decoding with draft length 4,
the k-th drafted token (k=1..4) can see target hidden states only up to k positions back:
lag k.
Forward (lookup only): x = Ht[t-lag] * in_scale; code_c = nearest prototype P[c] to chunk c
of x; delta = sum_c T[c, code_c]; h = Hd[t] + gain[lag] * delta; q = softmax(h @ E^T / tau[lag]).
Metric: alpha = sum min(p, q), averaged over lags 1..4 (top-256 lower bound on val2/test2,
full vocabulary on val/test).
"""
import sys, os, time, json, argparse, importlib.util, resource, torch, torch.nn.functional as F
R = os.environ.get("GLUT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R)
import lib
SEED = int(os.environ.get("SEED", "0"))
torch.set_num_threads(int(os.environ.get("THREADS", "8"))); torch.manual_seed(SEED)
CACHE = os.environ.get("HEAD_CACHE", f"{R}/feat/cache"); DT, DD, LAGS = 2048, 1024, (1, 2, 3, 4)
BUDGET = 2 * 1024 * 1024        # bytes read per token by the head (~1.7% of the drafter's 123.8 MB)
STORAGE = 64 * 1024 * 1024      # table entries C*K*1024
BUILD_LIMIT = 1200              # seconds

ap = argparse.ArgumentParser(); ap.add_argument("head"); ap.add_argument("--outdir", required=True)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)

src = open(a.head).read()
for bad in ("feat/cache", "val2", "test2", "_target.pt", "_draft.pt", "load_split", "val_target", "test_ids", "setattr(lib", "eval_head"):
    if bad in src: print(f"INVALID: forbidden string {bad!r} in head.py"); print("RESULT", json.dumps({"valid": False})); sys.exit(0)

from transformers import AutoModelForCausalLM
E = AutoModelForCausalLM.from_pretrained(lib.DRAFT, dtype=torch.float32).lm_head.weight.data
def load(s): return torch.load(f"{CACHE}/{s}_target.pt"), torch.load(f"{CACHE}/{s}_draft.pt")
tr = [load(s) for s in ("calib", "extra", "extra2")]
train = {"Ht": torch.cat([t["h"] for t, _ in tr]), "Hd": torch.cat([d["h"] for _, d in tr]),
         "TP": torch.cat([t["tp"] for t, _ in tr]), "TI": torch.cat([t["ti"].int() for t, _ in tr]), "E": E}
del tr
ctx = {"lags": LAGS, "budget_bytes": BUDGET, "storage_entries": STORAGE, "time_limit_s": BUILD_LIMIT - 60, "seed": SEED}

spec_ = importlib.util.spec_from_file_location("head", a.head); head = importlib.util.module_from_spec(spec_)
t0 = time.time(); spec_.loader.exec_module(head); spec = head.build(train, ctx); bt = time.time() - t0
del train
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print(f"build {bt:.0f}s peak_rss {peak:.1f} GB", flush=True)

def fail(msg): print("INVALID:", msg); print("RESULT", json.dumps({"valid": False, "reason": msg})); sys.exit(0)
P = spec["P"].float(); C, K, L = P.shape
if C * L != DT: fail(f"C*L must be {DT}")
bits = int(spec.get("bits", 8))
if bits not in (4, 8, 16): fail("bits must be 4, 8 or 16")
T = spec["T"].float().reshape(C, K, DD)
in_scale = spec.get("in_scale"); in_scale = None if in_scale is None else in_scale.float().reshape(DT)
gain = [float(g) for g in spec.get("gain", [1.0] * 4)]; tau = [float(t) for t in spec.get("tau", [1.0] * 4)]
if len(gain) != 4 or len(tau) != 4 or min(tau) <= 0: fail("gain/tau need 4 entries (lags 1..4), tau > 0")
nbytes = C * DD * bits / 8 + 2 * C * K * L + (2 * DT if in_scale is not None else 0) + 4 * DD
if nbytes > BUDGET: fail(f"bytes/token {nbytes:.0f} > {BUDGET}")
if C * K * DD > STORAGE: fail(f"storage {C * K * DD} > {STORAGE}")
if bt > BUILD_LIMIT: fail(f"build took {bt:.0f}s > {BUILD_LIMIT}s")
# quantize tables like lib.LUTLinear: per-column range r, per-codebook scale s
if bits < 16:
    qm = 2 ** (bits - 1) - 1
    r = T.abs().amax((0, 1)).clamp(min=1e-12); Tn = T / r; s = Tn.abs().amax((1, 2)).clamp(min=1e-12) / qm
    T = (Tn / s[:, None, None]).round().clamp(-qm - 1, qm) * s[:, None, None] * r
else:
    T = T.half().float()
Tf = T.reshape(C * K, DD); Ph = P.half().float()

@torch.no_grad()
def codes(Ht):  # Ht: S,T,2048 -> S,T,C flat row ids
    x = Ht.float().reshape(-1, DT)
    if in_scale is not None: x = x * in_scale.half().float()
    x = x.reshape(-1, C, L).transpose(0, 1)
    d = -2 * x @ Ph.transpose(1, 2) + (Ph * Ph).sum(-1)[:, None, :]
    return (d.argmin(-1).transpose(0, 1) + torch.arange(C) * K).int().reshape(*Ht.shape[:2], C)

@torch.no_grad()
def alpha(split, full_P=None, bsz=512):
    t, d = load(split); cd = codes(t["h"]); Hd = d["h"]; S, Tn = Hd.shape[:2]; out = {}
    tp = t["tp"].float(); ti = t["ti"].long()
    for li, lag in enumerate(LAGS):
        c = torch.zeros_like(cd); c[:, lag:] = cd[:, :-lag]; m = torch.zeros(S, Tn, dtype=torch.bool); m[:, lag:] = True
        c, m, hd = c.reshape(-1, C), m.reshape(-1), Hd.reshape(-1, DD).float(); acc = 0.0
        for i in range(0, hd.shape[0], bsz):
            h = hd[i:i + bsz]
            h = h + gain[li] * F.embedding_bag(c[i:i + bsz], Tf, mode="sum") * m[i:i + bsz, None]
            q = F.softmax(h @ E.T / tau[li], -1)
            if full_P is not None: acc += torch.minimum(full_P[i:i + bsz].float(), q).sum().item()
            else:
                tpi, tii = tp.reshape(-1, tp.shape[-1])[i:i + bsz], ti.reshape(-1, ti.shape[-1])[i:i + bsz]
                acc += torch.minimum(tpi, q.gather(1, tii)).sum().item()
        out[lag] = round(acc / hd.shape[0], 4)
    out["mean"] = round(sum(out[l] for l in LAGS) / 4, 4); return out

v2 = alpha("val2"); print("val2 alpha by lag", v2, flush=True)
res = {"valid": True, "val_alpha": v2["mean"], "val2": v2, "bytes_per_token": int(nbytes), "bytes_frac": round(nbytes / 880_803_840, 5), "C": C, "K": K, "L": L,
       "bits": bits, "build_s": round(bt), "tau": tau, "gain": gain}
if True:
    rep = {"val2": v2, "test2": alpha("test2")}
    for s in ("val", "test"):
        _, Pt = lib.load_split(s); rep[s] = alpha(s, full_P=Pt.reshape(-1, Pt.shape[-1]))
    json.dump(rep, open(f"{a.outdir}/test.json", "w"))
print("RESULT", json.dumps(res), flush=True)
