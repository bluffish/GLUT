"""GPTQ weight-quantization baselines (Frantar et al. 2022), CPU, sequential.

Same calibration data as the LUT drafter (data/calib_ids.pt). Asymmetric min-max
groups of size g along the input dim, damp 1%, true-sequential within each layer
(q/k/v -> o -> gate/up -> down), inputs taken from the already-quantized prefix.
Usage: gptq.py BITS GROUP [BITS GROUP ...]  -> appends to baselines.json
"""
import json, sys, math, time, torch, lib

BS = 4
SUBS = [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], ["self_attn.o_proj"],
        ["mlp.gate_proj", "mlp.up_proj"], ["mlp.down_proj"]]


class Stop(Exception):
    pass


def qparams(w, bits):                      # w [m, g]
    mn, mx = w.amin(1, keepdim=True), w.amax(1, keepdim=True)
    q = 2 ** bits - 1
    s = (mx - mn).clamp(min=1e-8) / q
    z = (-mn / s).round()
    return s, z, q


def quant(w, s, z, q):
    return ((w / s).round() + z).clamp(0, q).sub(z).mul(s)


def gptq(W, H, bits, g, damp=0.01, blk=128):
    W = W.clone().float()
    m, d = W.shape
    H = H.clone()
    dead = H.diag() == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * H.diag().mean() * torch.eye(d)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    for i1 in range(0, d, blk):
        i2 = min(i1 + blk, d)
        W1, Q1, E1 = W[:, i1:i2].clone(), torch.zeros(m, i2 - i1), torch.zeros(m, i2 - i1)
        Hi = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            c = i1 + i
            if c % g == 0:
                s, z, q = qparams(W1[:, i:i + g], bits)   # g <= blk and aligned: group lies in this block
            w = W1[:, i]
            qq = quant(w[:, None], s, z, q)[:, 0]
            Q1[:, i] = qq
            e = (w - qq) / Hi[i, i]
            W1[:, i:] -= e[:, None] * Hi[i, i:][None]
            E1[:, i] = e
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q


def rtn(W, bits, g):
    Wg = W.view(W.shape[0], -1, g)
    s, z, q = qparams(Wg.reshape(-1, g), bits)
    return quant(Wg.reshape(-1, g), s, z, q).view_as(W)


@torch.no_grad()
def run(bits, g):
    model = lib.load_draft()
    calib = torch.load(f"{lib.DATA}/calib_ids.pt")
    layers = model.model.layers
    hs, kws = [], []

    def hook(m, args, kwargs):
        kw = dict(kwargs); h = args[0] if args else kw.pop("hidden_states")
        hs.append(h.clone()); kws.append(kw); raise Stop
    hk = layers[0].register_forward_pre_hook(hook, with_kwargs=True)
    for b in calib.split(BS):
        try:
            model(b, use_cache=False)
        except Stop:
            pass
    hk.remove()
    t0 = time.time()
    for li, layer in enumerate(layers):
        for sub in SUBS:
            mods = {n: layer.get_submodule(n) for n in sub}
            H = torch.zeros(mods[sub[0]].in_features, mods[sub[0]].in_features)
            cnt = [0]

            def hk(m, i):
                x = i[0].reshape(-1, i[0].shape[-1]).float()
                H.addmm_(x.T, x); cnt[0] += x.shape[0]
                raise Stop
            h = mods[sub[0]].register_forward_pre_hook(hk)
            for x, kw in zip(hs, kws):
                try:
                    layer(x, **kw)
                except Stop:
                    pass
            h.remove()
            H *= 2 / cnt[0]
            for n, m in mods.items():
                m.weight.data.copy_(gptq(m.weight.data, H, bits, g).to(m.weight.dtype))
        hs = [(lambda o: o[0] if isinstance(o, tuple) else o)(layer(x, **kw)) for x, kw in zip(hs, kws)]
        print(f"layer {li} {time.time() - t0:.0f}s", flush=True)
    r = {"bytes_frac": round(bits / 16 + 2 / g, 4)}
    for split in ("val", "test"):
        ids, Pt = lib.load_split(split)
        r.update({f"{split}_{k}": round(v, 4) for k, v in lib.evaluate(model, ids, Pt).items()})
    return r


@torch.no_grad()
def run_rtn(bits, g):
    model = lib.load_draft()
    for m in lib.projections(model).values():
        m.weight.data.copy_(rtn(m.weight.data.float(), bits, g))
    r = {"bytes_frac": round(bits / 16 + 2 / g, 4)}
    for split in ("val", "test"):
        ids, Pt = lib.load_split(split)
        r.update({f"{split}_{k}": round(v, 4) for k, v in lib.evaluate(model, ids, Pt).items()})
    return r


if __name__ == "__main__":
    a = sys.argv[1:]
    for i in range(0, len(a), 2):
        bits, g = int(a[i].lstrip("r")), int(a[i + 1])
        tag = f"W{bits} g{g} " + ("RTN" if a[i].startswith("r") else "GPTQ")
        r = run_rtn(bits, g) if a[i].startswith("r") else run(bits, g)
        print(tag, json.dumps(r), flush=True)
        path = f"{lib.ROOT}/baselines.json"
        b = json.load(open(path)); b[tag] = r
        json.dump(b, open(path, "w"), indent=1)
