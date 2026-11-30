"""Train the int8 tables of a converted lookup drafter against the target.

Start   a lookup drafter built by drafter.py (xbuild.py): every projection a lib.LUTLinear.
Trained the int8 table entries of the tables selected by --only, and a bias per trained table. The
        prototypes (the encoders) and the table steps (per-codebook s, per-column r) stay as
        converted, so the result has exactly the format and the bytes per token of the start.
Tables  Each entry is a real number u in units of its own int8 step; the forward pass uses round(u)
        (straight-through gradient). u starts at the converted integer plus a uniform offset in
        (-0.5, 0.5): the forward pass is unchanged at the start, and entries do not all reach a
        rounding boundary on the same step. The learning rate is in int8 steps per update.
Forward the lookup computation itself (codes from the nearest prototype, sum of table rows). The
        reported numbers come from the exported int8 lib.LUTLinear drafter, not the training modules.
Backward a table layer has no gradient with respect to its input (the codes are an argmin).
        --ste 0 (default): none. With every code held fixed the final hidden state is the embedding
          plus a sum of o_proj and down_proj rows, so the gradient of those rows is exact as long
          as codes downstream do not move. This is what works, for the later layers only.
        --ste 1: the dense layer's weight as the input gradient (joint/common.py). Makes it worse.
        --ste 2: the slope of the table itself. Makes it worse.
Formats int8 tables are trained as above. A 16-bit (fp16) table has no integer step: its entries are trained
        as real numbers, with the learning rate in units of 1/127 of the 99.9th-percentile magnitude of its
        column. An encoder's input scale and Hadamard rotation (drafter.py's INSCALE and HAD) are kept.
Loss    total variation distance to the target (1 - acceptance), the target run online on the same
        batch. --kl adds KL(target || drafter), which lowers KL and lowers acceptance.

See EXTENSIONS.md, section 3, for what each of these choices did.

Usage: python qat/train.py --init runs/base572p2.pt --out runs/tail14 --train-tokens 4000000
"""
import argparse, json, math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib, xlib

ap = argparse.ArgumentParser()
ap.add_argument("--init", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--train-tokens", type=int, default=2_000_000)
ap.add_argument("--batch", type=int, default=16, help="sequences of 256 tokens per step")
ap.add_argument("--lr", type=float, default=0.02, help="table learning rate, in int8 steps per update")
ap.add_argument("--norm-lr", type=float, default=0.0, help="RMSNorm gains: this x lr x std of the gain vector (0: frozen)")
ap.add_argument("--bias-lr", type=float, default=1.0, help="table biases: this x lr, in table steps per update (0: frozen)")
ap.add_argument("--warmup", type=int, default=50)
ap.add_argument("--kl", type=float, default=0.0, help="weight of KL(target || drafter)")
ap.add_argument("--tv", type=float, default=1.0, help="weight of the total variation distance (1 - acceptance)")
ap.add_argument("--skip-checks", action="store_true")
ap.add_argument("--only", default=r"layers\.(1[4-9]|2[0-7])\.(self_attn\.o_proj|mlp\.down_proj)",
                help="regex: train only the tables whose module name matches (default: output tables of the last 14 layers)")
ap.add_argument("--final-norm-lr", type=float, default=0.0, help="final RMSNorm gain: this x std of the gain vector per update")
ap.add_argument("--ste", type=int, default=0, help="input gradient of a table layer: 0 none, 1 the dense weight, "
                "2 the slope of the table itself (least-squares linear fit of its rows on its prototypes)")
ap.add_argument("--pow2", type=int, default=0, help="first re-quantize the tables to power-of-two steps (integer kernel)")
ap.add_argument("--mm", default="fp32", choices=["bf16", "fp32"])
ap.add_argument("--eval-every", type=int, default=250)
ap.add_argument("--ckpt-every", type=int, default=1000)
ap.add_argument("--val-seqs", type=int, default=16, help="valbig sequences scored during training")
ap.add_argument("--eval-sets", nargs="+", default=["val", "test", "valbig", "testbig"])
ap.add_argument("--save", type=int, default=1, help="save the exported drafter")
ap.add_argument("--adam8bit", action="store_true")
ap.add_argument("--check", action="store_true", help="only run the start-up checks")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
dev = "cuda"
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed)
LOG = open(f"{args.out}/log.txt", "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


class OneHotMM(torch.autograd.Function):
    """y = A T with A the one-hot code matrix [N, C*K]: the sum of one table row per codebook, as a
    dense product (faster on a GPU than gathering rows). Only the codes are kept for the backward pass."""

    @staticmethod
    def forward(ctx, idx, T):
        ctx.save_for_backward(idx)
        ctx.ck = T.shape[0]
        A = torch.zeros(idx.shape[0], T.shape[0], dtype=T.dtype, device=T.device).scatter_(1, idx, 1.0)
        return A @ T

    @staticmethod
    def backward(ctx, gy):
        idx, = ctx.saved_tensors
        A = torch.zeros(idx.shape[0], ctx.ck, dtype=gy.dtype, device=gy.device).scatter_(1, idx, 1.0)
        return None, A.t() @ gy


class LUTQAT(nn.Module):
    def __init__(self, lut, Wd, gen):
        super().__init__()
        assert lut.bits in (8, 16)
        C, K, L, m = lut.C, lut.K, lut.L, lut.m
        self.C, self.K, self.L, self.m, self.bits, self.had = C, K, L, m, lut.bits, lut.had
        self.register_buffer("in_scale", None if lut.in_scale is None else lut.in_scale.float().clone())
        self.register_buffer("P", lut.P.float().clone())
        self.register_buffer("Pn", (self.P * self.P).sum(-1)[:, None, :])
        self.register_buffer("off", torch.arange(C) * K)
        self.register_buffer("bias0", torch.zeros(m) if lut.bias is None else lut.bias.float().clone())
        if lut.bits == 8:
            self.register_buffer("s", lut.s.float().clone())
            self.register_buffer("r", lut.r.float().clone())
            self.register_buffer("bstep", self.s.mean() * self.r)        # one table step per column, for the bias
            u = lut.Tq.float() + (torch.rand(C, K, m, generator=gen) - 0.5) * 0.98
            self.q0 = lut.Tq.clone().reshape(C * K, m)    # stays on the CPU; only for the entries-changed count
        else:
            # fp16 table (no integer step): real-valued entries in units of 1/127 of the column's
            # 99.9th-percentile magnitude, so that the learning rate means about what it means for int8.
            # The few very large rows (the position-0 sink cells) do not set the unit.
            T = lut.Tq.float().reshape(C * K, m)
            step = T.abs().kthvalue(max(1, int(0.999 * C * K)), dim=0).values.clamp(min=1e-12) / 127
            self.register_buffer("s", torch.ones(C))
            self.register_buffer("r", step)
            self.register_buffer("bstep", step.clone())
            u = T / step
            self.q0 = u.clone()                           # stays on the CPU; only for the entries-changed count
        self.u = nn.Parameter(u.reshape(C * K, m).contiguous())
        self.beta = nn.Parameter(torch.zeros(m))
        self.register_buffer("Wd", None if Wd is None else Wd.to(torch.bfloat16))
        self.mm = torch.bfloat16 if args.mm == "bf16" else torch.float32

    @torch.no_grad()
    def codes(self, xf):
        if self.in_scale is not None:
            xf = xf * self.in_scale
        if self.had:
            xf = lib.fwht(xf, self.had)
        xs = xf.reshape(-1, self.C, self.L).transpose(0, 1)
        return (self.Pn - 2 * xs @ self.P.transpose(1, 2)).argmin(-1).transpose(0, 1) + self.off

    def ints(self):
        return self.u.detach().round().clamp(-128, 127)

    def n_changed(self):
        """Entries that differ from the converted table (fp16: moved by more than half a unit)."""
        if self.bits == 16:
            return ((self.u.detach().cpu() - self.q0).abs() > 0.5).sum().item()
        return (self.ints().to(torch.int8).cpu() != self.q0).sum().item()

    def table(self):
        if self.bits == 16:
            return self.u * self.r
        q = self.u + (self.ints() - self.u).detach()
        return (q.view(self.C, self.K, self.m) * self.s[:, None, None] * self.r).view(self.C * self.K, self.m)

    def forward(self, x):
        sh = x.shape
        xf = x.reshape(-1, sh[-1]).float()
        idx = self.codes(xf)
        y = OneHotMM.apply(idx, self.table().to(self.mm)).float() + self.bias0 + self.beta * self.bstep
        if self.Wd is not None and torch.is_grad_enabled():
            yd = (xf.to(torch.bfloat16) @ self.Wd.t()).float()
            y = y + (yd - yd.detach())
        return y.reshape(*sh[:-1], self.m).to(x.dtype)

    @torch.no_grad()
    def export(self):
        mod = lib.LUTLinear.__new__(lib.LUTLinear)
        nn.Module.__init__(mod)
        mod.C, mod.K, mod.L, mod.m, mod.bits, mod.had = self.C, self.K, self.L, self.m, self.bits, self.had
        if self.bits == 16:
            Tq, r = (self.u.detach() * self.r).view(self.C, self.K, self.m).half(), torch.ones_like(self.r)
        else:
            Tq, r = self.ints().view(self.C, self.K, self.m).to(torch.int8), self.r
        for k, v in (("P", self.P), ("Tq", Tq), ("r", r), ("s", self.s),
                     ("bias", self.bias0 + self.beta.detach() * self.bstep), ("in_scale", self.in_scale)):
            mod.register_buffer(k, v)
        return mod


def table_slope(lut):
    """The linear map that best describes a table: per chunk, the least-squares fit of the K table rows
    on the K prototypes (both centered). [m, d]. Unlike the dense weight it includes whatever the
    conversion folded into the table (the residual-drift correction of o_proj and down_proj)."""
    P = lut.P.float()
    T = lut.Tq.float() * lut.s[:, None, None] * lut.r
    Pc, Tc = P - P.mean(1, keepdim=True), T - T.mean(1, keepdim=True)
    G = Pc.transpose(1, 2) @ Pc
    G = G + 1e-6 * G.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(P.shape[2])
    W = torch.linalg.solve(G, Pc.transpose(1, 2) @ Tc)          # C, L, m
    return W.reshape(-1, W.shape[-1]).t().contiguous()


def reparam_weight(name, W, rep):
    """The dense weight in the basis the converted layer uses (drafter.py permutes and rescales the
    MLP intermediate dimension)."""
    li = int(name.split(".layers.")[1].split(".")[0])
    perm, ds = rep["perm"][li], rep["dscale"][li]
    kind = name.rsplit(".", 1)[1]
    if perm is None:
        return W
    if kind == "gate_proj":
        return W[perm]
    if kind == "up_proj":
        return W[perm] * (1 if ds is None else ds[:, None])
    if kind == "down_proj":
        return W[:, perm] / (1 if ds is None else ds[None, :])
    return W


# ---------------------------------------------------------------- model
t0 = time.time()
ck = torch.load(args.init, map_location="cpu")
rep = ck.get("reparam")
assert rep is not None or args.ste != 1, "the drafter file has no reparametrization record; rebuild with xbuild.py or use --ste 0"
del ck
model = xlib.load_lut(args.init)
dense = lib.projections(lib.load_draft())
names = [n for n, m in model.named_modules() if isinstance(m, lib.LUTLinear)]
gen = torch.Generator().manual_seed(args.seed)
slope_diff = {}
for n in names:
    p, a = n.rsplit(".", 1)
    lut = model.get_submodule(n)
    if args.pow2 and lut.bits == 8:
        xlib.requant(lut, pow2=True)
    Wd = reparam_weight(n, dense[n].weight.data.float(), rep) if args.ste else None
    if args.ste == 2:
        Ws = table_slope(lut)
        slope_diff.setdefault(a, []).append(((Ws - Wd).pow(2).sum() / Wd.pow(2).sum()).item())
        Wd = Ws
    setattr(model.get_submodule(p), a, LUTQAT(lut, Wd, gen))
del dense
for p in model.parameters():
    p.requires_grad_(False)
model = model.to(dev)
target = lib.load_target().to(dev)
for p in target.parameters():
    p.requires_grad_(False)
mods = [model.get_submodule(n) for n in names]
Wout = model.lm_head.weight
d = Wout.shape[1]
valsub = xlib.load_ids("valbig")[:args.val_seqs]
log("config", json.dumps(vars(args)))
if slope_diff:
    log("table slope vs dense weight, relative squared difference by projection: "
        + ", ".join(f"{k} {sum(v) / len(v):.2f} (max {max(v):.2f})" for k, v in slope_diff.items()))
log(f"loaded {len(mods)} table layers, {sum(m.u.numel() for m in mods) / 1e9:.2f}B table entries ({time.time() - t0:.0f}s)")


@torch.no_grad()
def startup_checks():
    """1. The training modules reproduce the saved lookup drafter: layer by layer on the same input,
       and in acceptance (logits differ between any two implementations, because rounding-level
       differences flip codes downstream; acceptance should not).
    2. The dense weights used for the input gradient describe the same layers as the tables."""
    ref = xlib.load_lut(args.init)
    if args.pow2:
        for m in ref.modules():
            if isinstance(m, lib.LUTLinear) and m.bits == 8:
                xlib.requant(m, pow2=True)
    ref = ref.to(dev)
    ids = valsub[:2].to(dev)
    la, lb = model(ids).logits.float(), ref(ids).logits.float()
    log(f"check 1: training modules vs {'re-quantized (pow2) ' if args.pow2 else ''}saved drafter: mean TV between outputs "
        f"{0.5 * (F.softmax(la, -1) - F.softmax(lb, -1)).abs().sum(-1).mean().item():.4f}")
    worst, hooks = [], []
    for n, m in zip(names, mods):
        def hk(mod, inp, out, n=n):
            yr = ref.get_submodule(n)(inp[0]).float()
            worst.append((((out.float() - yr).pow(2).sum() / yr.pow(2).sum()).item(), n))
        hooks.append(m.register_forward_hook(hk))
    model(ids)
    for h in hooks:
        h.remove()
    worst.sort(reverse=True)
    log("         per layer on the same input, relative squared difference: worst " + ", ".join(f"{n.split('layers.')[1]} {e:.1e}" for e, n in worst[:3]))
    va = lambda mdl: xlib.summarize(xlib.eval_online(mdl, target, valsub, 2, dev))["alpha"]
    a_ref, a_mod = va(ref), va(model)
    torch.backends.cuda.matmul.allow_tf32 = True
    a_tf = va(model)
    torch.backends.cuda.matmul.allow_tf32 = False
    log(f"         val alpha: saved drafter {a_ref:.4f}; training modules ({args.mm} products) {a_mod:.4f}; with TF32 matmul {a_tf:.4f}")
    del ref
    if args.ste:
        err = {}
        hooks = []
        for n, m in zip(names, mods):
            def hk(mod, inp, out, n=n):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                yd = (x.to(torch.bfloat16) @ mod.Wd.t()).float()
                y = out.reshape(-1, out.shape[-1]).float()
                e = ((y - yd).pow(2).sum() / yd.pow(2).sum()).item()
                err.setdefault(n.rsplit(".", 1)[1], []).append(e)
            hooks.append(m.register_forward_hook(hk))
        model(ids)
        for h in hooks:
            h.remove()
        log("check 2: table output vs dense output on the same input, relative squared error by projection: "
            + ", ".join(f"{k} {sum(v) / len(v):.3f} (max {max(v):.3f})" for k, v in err.items()))


if not args.skip_checks:
    startup_checks()
if args.check:
    sys.exit(0)

# ---------------------------------------------------------------- optimizer
import re
tmods = [m for n, m in zip(names, mods) if re.search(args.only, n)]
for m in tmods:
    m.u.requires_grad_(True)
    m.beta.requires_grad_(args.bias_lr > 0)
groups = [{"params": [m.u for m in tmods], "lr": args.lr}]
if args.bias_lr > 0:
    groups.append({"params": [m.beta for m in tmods], "lr": args.lr * args.bias_lr})
if args.final_norm_lr > 0:
    fn = model.model.norm.weight
    fn.requires_grad_(True)
    groups.append({"params": [fn], "lr": args.final_norm_lr * fn.detach().std().item()})
for n, p in model.named_parameters():
    if "norm" in n and args.norm_lr > 0 and not p.requires_grad:
        p.requires_grad_(True)
        groups.append({"params": [p], "lr": args.norm_lr * args.lr * max(p.detach().std().item(), 1e-3)})
params = [p for g in groups for p in g["params"]]
if args.adam8bit:
    import bitsandbytes as bnb
    opt = bnb.optim.Adam8bit(groups, betas=(0.9, 0.99))
else:
    opt = torch.optim.Adam(groups, betas=(0.9, 0.99), fused=True)
base_lr = [g["lr"] for g in opt.param_groups]
log(f"training {sum(p.numel() for p in params) / 1e6:.1f}M parameters in {len(tmods)} tables")

train = xlib.load_ids("train")
n_seq = min(train.shape[0], args.train_tokens // xlib.SEQ)
steps = n_seq // args.batch
order = torch.randperm(train.shape[0], generator=torch.Generator().manual_seed(args.seed))[:n_seq]
ckpt_path = f"{args.out}/ckpt.pt"
start, curve = 0, []
if os.path.exists(ckpt_path):
    c = torch.load(ckpt_path, map_location="cpu")
    with torch.no_grad():
        for p, v in zip(params, c["params"]):
            p.copy_(v)
    start, curve = c["step"], c["curve"]
    del c
    log(f"resumed at step {start}")


def save_ckpt(step):
    torch.save({"step": step, "curve": curve, "params": [p.detach().cpu() for p in params]}, ckpt_path + ".tmp")
    os.replace(ckpt_path + ".tmp", ckpt_path)


@torch.no_grad()
def frac_changed():
    """Fraction of the trained tables' int8 entries that differ from the converted drafter's."""
    return sum(m.n_changed() for m in tmods) / max(1, sum(m.u.numel() for m in tmods))


@torch.no_grad()
def val_alpha():
    model.eval()
    return xlib.summarize(xlib.eval_online(model, target, valsub, 2, dev))


torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
log(f"{n_seq} sequences, {steps} steps of {args.batch}; start: val {json.dumps(val_alpha())}")
t0 = time.time()
CH = 512
for step in range(start, steps):
    for g, b in zip(opt.param_groups, base_lr):
        g["lr"] = b * min(1.0, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * step / max(1, steps - 1)))
    ids = train[order[step * args.batch:(step + 1) * args.batch]].to(dev)
    with torch.no_grad():
        ht = target.model(input_ids=ids).last_hidden_state.reshape(-1, target.config.hidden_size)
    h = model.model(input_ids=ids).last_hidden_state
    hf = h.reshape(-1, d)
    N = hf.shape[0]
    g_h = torch.empty_like(hf)
    kl_sum = a_sum = 0.0
    for c in range(0, N, CH):
        hc = hf[c:c + CH].detach().float().requires_grad_(True)
        with torch.no_grad():
            lp = F.log_softmax(target.lm_head(ht[c:c + CH]).float(), -1)
            p = lp.exp()
        lq = F.log_softmax(hc @ Wout.t(), -1)
        kl = (p * (lp - lq)).sum(-1).sum()
        acc = torch.minimum(p, lq.exp()).sum(-1).sum()
        loss = (args.kl * kl + args.tv * (hc.shape[0] - acc)) / N
        g_h[c:c + CH] = torch.autograd.grad(loss, hc)[0].to(g_h.dtype)
        kl_sum += kl.item()
        a_sum += acc.item()
        del lp, p, lq, kl, acc, loss, hc
    hf.backward(g_h)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    if step % 25 == 0:
        log(f"step {step}/{steps} KL {kl_sum / N:.4f} train alpha {a_sum / N:.4f} ({time.time() - t0:.0f}s, "
            f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)")
    if (step + 1) % args.eval_every == 0 or step == steps - 1:
        v = val_alpha()
        curve.append((step + 1, kl_sum / N, a_sum / N, v["alpha"], v["kl"]))
        log(f"  eval at step {step + 1}: val alpha {v['alpha']:.4f} KL {v['kl']:.4f}, table entries changed {frac_changed():.4f}")
    if (step + 1) % args.ckpt_every == 0 and step + 1 < steps:
        save_ckpt(step + 1)
train_s = time.time() - t0
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# ---------------------------------------------------------------- export and score the int8 drafter
v_train_mod = val_alpha()
changed = frac_changed()
for n, q in zip(names, mods):
    p, a = n.rsplit(".", 1)
    setattr(model.get_submodule(p), a, q.export())
del mods, opt, params
torch.cuda.empty_cache()
model.eval()
v_export = xlib.summarize(xlib.eval_online(model, target, valsub, 2, dev))
log(f"val (first {args.val_seqs} of valbig): training modules {v_train_mod['alpha']:.4f}, exported int8 drafter {v_export['alpha']:.4f}")
res, per = xlib.eval_sets(model, target, args.eval_sets, dev)
out = dict(args=vars(args), steps=steps, entries_changed=changed, train_seconds=round(train_s), bytes_frac=round(xlib.bytes_frac(model), 4),
           curve=curve, val_training_modules=v_train_mod, val_exported=v_export, eval=res, per_seq=per)
json.dump(out, open(f"{args.out}/results.json", "w"), indent=1)
for s, r_ in res.items():
    log(f"FINAL {s}: alpha {r_['alpha']:.4f} [{r_['alpha_lo']:.4f}, {r_['alpha_hi']:.4f}] greedy {r_['greedy']:.4f} KL {r_['kl']:.4f}")
if args.save:
    model = model.cpu()
    meta = {n: dict(C=m.C, K=m.K, L=m.L, m=m.m, bits=m.bits, had=m.had) for n in names for m in [model.get_submodule(n)]}
    torch.save({"state": model.state_dict(), "meta": meta, "reparam": rep}, f"{args.out}/lut.pt")
if os.path.exists(ckpt_path):
    os.remove(ckpt_path)
log("DONE")
