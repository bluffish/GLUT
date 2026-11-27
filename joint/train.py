"""Joint trainer (target-feature injection + drafter LoRA/norms). Env: TAG, POINTS (e.g. 0,7,14,21), RANK (table-LoRA rank, 0 = drafter frozen),
NORMS (1 = train RMSNorm gains), PQL/PQK (feature PQ), STEPS, LR, BS, EVAL_EVERY, NTRAIN."""
import os, sys, json, time, math, random, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

E = os.environ.get
TAG = E("TAG", "dev"); POINTS = tuple(int(p) for p in __import__("re").split(r"[,:_ ]", E("POINTS", "0,7,14,21")) if p)
RANK = int(E("RANK", "8")); NORMS = int(E("NORMS", "1")); PQL, PQK = int(E("PQL", "4")), int(E("PQK", "64"))
STEPS = int(E("STEPS", "600")); LR = float(E("LR", "1e-3")); BS = int(E("BS", "2"))
EVAL_EVERY = int(E("EVAL_EVERY", "100")); NTRAIN = int(E("NTRAIN", "576")); TIME_LIMIT = float(E("TIME_LIMIT", "1e9"))
OUT = f"{R}/joint/runs/{TAG}"; os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); random.seed(0)
torch.set_num_threads(int(E("THREADS", "8")))
log = open(f"{OUT}/log.txt", "a")
def P_(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
P_("config", dict(DENSE=E("DENSE", "0"), TAG=TAG, POINTS=POINTS, RANK=RANK, NORMS=NORMS, PQL=PQL, PQK=PQK, STEPS=STEPS, LR=LR, BS=BS, NTRAIN=NTRAIN))
t0 = time.time()

# ---------------- feature PQ (fit once per L,K; cached)
TRS = tuple(x for x in __import__("re").split(r"[,:]", E("TRS", "calib,extra,extra2")) if x)
pq_path = f"{CACHE}/ml_pq_L{PQL}K{PQK}.pt"
if os.path.exists(pq_path):
    pk = torch.load(pq_path, map_location="cpu")
else:
    g = torch.Generator().manual_seed(0)
    samp = []
    for s in TRS:
        H = load_feats(s); S = H.shape[0]
        i = torch.randint(S, (max(1, 40000 * S // 576),), generator=g); j = torch.randint(H.shape[1], i.shape, generator=g)
        samp.append(H[i, j])
    x = norm_feats(torch.cat(samp).to(DEV)); mu, sd = x.mean(0), x.std(0).clamp(min=1e-3)
    P = fit_pq((x - mu) / sd, PQL, PQK)
    pk = {"mu": mu.cpu(), "sd": sd.cpu(), "P": P.cpu()}; torch.save(pk, pq_path)
    P_("pq fit", round(time.time() - t0))
pq = PQ(pk["P"])

def codes_of(split):
    p = f"{CACHE}/{split}_mlc_L{PQL}K{PQK}.pt"
    if os.path.exists(p): return torch.load(p)
    H = load_feats(split); S, T = H.shape[:2]
    c = torch.cat([pq.encode(norm_feats(H[i:i + 8].to(DEV), pk["mu"].to(DEV), pk["sd"].to(DEV)).reshape(-1, 3 * DT)) for i in range(0, S, 8)])
    c = c.reshape(S, T, pq.C); torch.save(c, p); return c

# ---------------- data
tr_ids, tr_tp, tr_ti, tr_c = [], [], [], []
for s in TRS:
    t = torch.load(f"{CACHE}/{s}_target.pt", mmap=True)
    tr_ids.append(t["ids"]); tr_tp.append(t["tp"]); tr_ti.append(t["ti"]); tr_c.append(codes_of(s))
tr_ids, tr_tp, tr_ti, tr_c = (torch.cat(x)[:NTRAIN] for x in (tr_ids, tr_tp, tr_ti, tr_c))
P_("data", tr_ids.shape, round(time.time() - t0))

# ---------------- model
DENSE = int(E("DENSE", "0")); NOFEAT = int(E("NOFEAT", "0"))
model = (load_dense(RANK) if DENSE else load_drafter(RANK, E("LUT", f"{R}/speed/lut_drafter.pt"))).to(DEV)
inj = Inject(POINTS).to(DEV)
hooks = Hooks(model, POINTS)
params = list(inj.parameters())
lora = [p for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B")]
norms = [p for n, p in model.named_parameters() if "norm" in n] if NORMS else []
for p in lora + norms: p.requires_grad_(True)
groups = [{"params": params, "lr": LR}]
if lora: groups.append({"params": lora, "lr": float(E("LR_LORA", str(LR * 0.1)))})
if norms: groups.append({"params": norms, "lr": LR * 0.1})
opt = torch.optim.AdamW(groups, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 30) * 0.5 * (1 + math.cos(math.pi * min(i, STEPS) / STEPS)))
Wout = model.lm_head.weight
P_("params inj", sum(p.numel() for p in params), "lora", sum(p.numel() for p in lora), "norms", sum(p.numel() for p in norms), round(time.time() - t0))


def forward(ids, c, offset):
    T = ids.shape[1]
    lag = lag_layout(T, offset)
    sc, ok = shifted(c, lag)
    fh = pq.decode(sc.reshape(-1, pq.C)).reshape(*sc.shape[:2], -1)
    if NOFEAT: fh = torch.zeros_like(fh)   # control: same trainable params, no target information
    lagm = (lag * ok)[None].expand(ids.shape[0], -1).to(DEV)
    hooks.v = inj(fh, lagm)
    h = model.model(input_ids=ids.to(DEV)).last_hidden_state
    hooks.v = None
    return h, lag


def soft_ce(h, tp, ti, chunk=1024):
    h = h.reshape(-1, DD); tp = tp.reshape(-1, tp.shape[-1]).to(DEV).float(); ti = ti.reshape(-1, ti.shape[-1]).to(DEV).long()
    tp = tp / tp.sum(-1, keepdim=True)
    tot = 0
    for i in range(0, h.shape[0], chunk):
        lq = F.log_softmax(h[i:i + chunk] @ Wout.T, -1)
        tot = tot + -(tp[i:i + chunk] * lq.gather(1, ti[i:i + chunk])).sum()
    return tot / h.shape[0]


@torch.no_grad()
def evaluate(split, nseq=None, offsets=(0, 1, 2, 3), full=False, use_inj=True):
    t = torch.load(f"{CACHE}/{split}_target.pt", mmap=True); c = codes_of(split)
    ids = t["ids"][:nseq]; S, T = ids.shape
    if full:
        _, Pt = lib.load_split(split)
    acc = torch.zeros(5); cnt = torch.zeros(5)
    for o in offsets:
        for i in range(0, S, 4):
            if use_inj:
                h, lag = forward(ids[i:i + 4], c[i:i + 4], o)
            else:
                h = model.model(input_ids=ids[i:i + 4].to(DEV)).last_hidden_state; lag = lag_layout(T, o)
            for b in range(h.shape[0]):
                q = F.softmax(h[b] @ Wout.T, -1)
                if full:
                    a = torch.minimum(Pt[i + b].to(DEV).float(), q).sum(-1)
                else:
                    a = torch.minimum(t["tp"][i + b].to(DEV).float(), q.gather(1, t["ti"][i + b].to(DEV).long())).sum(-1)
                acc.index_add_(0, lag, a.cpu()); cnt.index_add_(0, lag, torch.ones(T))
    r = {k: round((acc[k] / cnt[k]).item(), 4) for k in (1, 2, 3, 4)}
    r["mean"] = round(sum(r.values()) / 4, 4)
    return r


def save():
    st = {"inj": inj.state_dict(), "points": POINTS, "pq": pq_path,
          "drafter": {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}}
    torch.save(st, f"{OUT}/ckpt.pt")


def final(use_inj=True):
    res = {s: evaluate(s, use_inj=use_inj) for s in ("val2", "test2", "test")}
    P_("FINAL", json.dumps(res)); json.dump(res, open(f"{OUT}/final.json", "w"), indent=1)


if E("EVAL_CKPT"):   # LUT drafter (LUT=...) + trained injection from a dense run
    inj.load_state_dict(torch.load(E("EVAL_CKPT"), map_location=DEV)["inj"]); final(); sys.exit()

if E("BASELINE"):
    final(use_inj=False); sys.exit()

best = -1; hist = []
r0 = evaluate("val2", 16); P_("eval val2[:16]", 0, r0); best = r0["mean"]; save()
order = torch.randperm(tr_ids.shape[0]).tolist(); pos = 0
model.train(False)
for step in range(1, STEPS + 1):
    if pos + BS > len(order): order = torch.randperm(tr_ids.shape[0]).tolist(); pos = 0
    b = order[pos:pos + BS]; pos += BS
    ts = time.time()
    h, lag = forward(tr_ids[b], tr_c[b], random.randrange(4))
    loss = soft_ce(h, tr_tp[b], tr_ti[b])
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(params + lora + norms, 1.0)
    opt.step(); sched.step()
    hist.append(loss.item())
    if step % 10 == 0 or step <= 3:
        P_(f"step {step} loss {sum(hist[-10:]) / len(hist[-10:]):.4f} {time.time() - ts:.1f}s/step t={time.time() - t0:.0f}")
    if step % EVAL_EVERY == 0 or step == STEPS or time.time() - t0 > TIME_LIMIT:
        r = evaluate("val2", 16)
        P_("eval val2[:16]", step, r)
        if r["mean"] > best:
            best = r["mean"]; save()
        if time.time() - t0 > TIME_LIMIT: break
P_("done", round(time.time() - t0))
ck = torch.load(f"{OUT}/ckpt.pt", map_location=DEV)
inj.load_state_dict(ck["inj"])
with torch.no_grad():
    nm = dict(model.named_parameters())
    for n, v in ck["drafter"].items(): nm[n].copy_(v)
final()
