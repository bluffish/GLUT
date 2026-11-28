"""Per-token time of every drafter format, the target and the output heads, kernels.c against
kernels2.c. Same protocol as bench_kernels.py: real sizes (28 layers x 7 projections, V = 151936),
random weights, the median over passes of calling every module once at batch N.

Lookup projections are built as drafter.py builds them: q/k/v share prototypes, gate/up share
prototypes. Table steps differ by powers of two across codebooks (shift drawn from --shift-probs).

Usage: THREADS=8 python speed/bench2.py [--out speed/kernels2.json] [--only lut]
"""
import argparse, gc, json, os, subprocess, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib, fast, fast2

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="speed/kernels2.json")
ap.add_argument("--only", default="")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--shift-probs", type=float, nargs="+", default=[0.35, 0.4, 0.2, 0.05])
ap.add_argument("--tag", default="")
a = ap.parse_args()
torch.manual_seed(0)
V = 151936
LAYER = lambda h, i, q, kv: [("q", h, q), ("k", h, kv), ("v", h, kv), ("o", q, h), ("gate", h, i), ("up", h, i), ("down", i, h)]
DR, TG = LAYER(1024, 3072, 2048, 1024), LAYER(2048, 6144, 2048, 1024)
SHARE = {"k": "q", "v": "q", "up": "gate"}


NSETS = 4   # input sets cycled over passes: a new set means new codes, so the table rows of the
            # previous pass are not the ones read (a drafter sees a new hidden state every token)


def _inputs(mods, N, nsets):
    dims = sorted({getattr(m, "d", None) or m.C * m.L for m in mods})
    return [{d: torch.randn(N, d) for d in dims} for _ in range(nsets)]


def timeit(mods, N, reps, nsets=NSETS):
    """Median ms per pass, calling every module from Python (bench_kernels.py's protocol, except
    that the input changes between passes; nsets=1 is the original fixed-input protocol)."""
    sets = _inputs(mods, N, nsets)
    key = lambda m: m.d if hasattr(m, "d") else m.C * m.L
    ts = []
    for r in range(reps + 3):
        xs = sets[r % nsets]
        fast2.reset_shared()
        t = time.perf_counter()
        for m in mods:
            m(xs[key(m)])
        ts.append(time.perf_counter() - t)
    ts = sorted(ts[3:])
    return round(ts[len(ts) // 2] * 1e3, 3)


def timeit_c(mods, N, reps, nsets=NSETS, share=True):
    """Median ms per pass with the whole pass inside C (no Python between projections)."""
    sets = _inputs(mods, N, nsets)
    runs = [fast2.make_pass(mods, xs, N, share) for xs in sets]
    ts = []
    for r in range(reps + 3):
        run = runs[r % nsets][0]
        t = time.perf_counter()
        run()
        ts.append(time.perf_counter() - t)
    ts = sorted(ts[3:])
    return round(ts[len(ts) // 2] * 1e3, 3)


def lut_layers(nl=28):
    """28 layers of raw lookup modules (lib.LUTLinear attribute layout) in the pow2 format."""
    out = []
    probs = torch.tensor(a.shift_probs)
    for _ in range(nl):
        P = {}
        for name, d, m in DR:
            C, K, L = d // 4, 16, 4
            src = SHARE.get(name, name)
            if src not in P:
                P[src] = torch.randn(C, K, L)
            mod = lib.LUTLinear.__new__(lib.LUTLinear)
            torch.nn.Module.__init__(mod)
            mod.C, mod.K, mod.L, mod.m, mod.bits, mod.had = C, K, L, m, 8, 0
            mod.P = P[src]
            mod.Tq = torch.randint(-127, 127, (C, K, m), dtype=torch.int8)
            mod.s = torch.pow(2.0, -torch.multinomial(probs, C, replacement=True).float()) * 0.01
            mod.s[0] = 0.01
            mod.r = torch.rand(m) + 0.5
            mod.bias = torch.randn(m)
            mod.in_scale = None
            out.append(mod)
    return out


def dense(kind, layer, nl=28):
    out = []
    for _ in range(nl):
        for name, d, m in layer:
            if kind == "bf16":
                out.append(fast.FastBF16(torch.empty(m, d, dtype=torch.bfloat16).normal_(0, .02)))
            else:
                out.append(fast.FastQ(torch.randn(m, d) * .02, int(kind[1]), 128))
    return out


def sysinfo():
    def sh(c):
        try:
            return subprocess.check_output(c, shell=True, text=True).strip()
        except Exception:
            return ""
    return dict(cpu=sh("lscpu | grep 'Model name' | sed 's/.*: *//'"), cores=sh("nproc"),
                thp=sh("cat /sys/kernel/mm/transparent_hugepage/enabled"), threads=os.environ.get("THREADS", "8"),
                torch_threads=torch.get_num_threads(), tag=a.tag)


res = {"sys": sysinfo()}
print(json.dumps(res["sys"]), flush=True)
want = lambda k: not a.only or any(w in k for w in a.only.split(","))


def put(k, v):
    res[k] = v
    print(k, v, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


for kind in ("bf16", "q4", "q2"):
    if want(f"draft_{kind}"):
        mods = dense(kind, DR)
        put(f"draft_{kind}_N1", timeit(mods, 1, a.reps))
        put(f"draft_{kind}_N1_c", timeit_c(mods, 1, a.reps))
        put(f"draft_{kind}_N6", timeit(mods, 6, a.reps))
        del mods; gc.collect()
if want("lut"):
    raw = lut_layers()
    old = [fast.FastLUT(m) for m in raw]
    put("draft_lut_N1_fixed_input", timeit(old, 1, a.reps, nsets=1))
    put("draft_lut_N1", timeit(old, 1, a.reps))
    put("draft_lut_N1_c", timeit_c(old, 1, a.reps))
    put("draft_lut_N6", timeit(old, 6, a.reps))
    del old; gc.collect()
    for tag, kw in (("", dict(pf=4, share=True, huge=True, mode="float")),
                    ("_int", dict(pf=4, share=True, huge=True, mode="int")),
                    ("_noshare", dict(pf=4, share=False, huge=True, mode="float")),
                    ("_nohuge", dict(pf=4, share=True, huge=False, mode="float")),
                    ("_pf0", dict(pf=0, share=True, huge=True, mode="float")),
                    ("_pf2", dict(pf=2, share=True, huge=True, mode="float")),
                    ("_pf8", dict(pf=8, share=True, huge=True, mode="float")),
                    ("_pf16", dict(pf=16, share=True, huge=True, mode="float")),
                    ("_int_pf0", dict(pf=0, share=True, huge=True, mode="int"))):
        fast2._ENC.clear()
        new = [fast2.FastLUT2(m, **kw) for m in raw]
        if not tag:
            put("draft_lut2_N1_fixed_input", timeit(new, 1, a.reps, nsets=1))
        put(f"draft_lut2{tag}_N1", timeit(new, 1, a.reps))
        put(f"draft_lut2{tag}_N1_c", timeit_c(new, 1, a.reps, share=kw["share"]))
        if not tag:
            put("draft_lut2_N6", timeit(new, 6, a.reps))
        del new; gc.collect()
    del raw; gc.collect()
if want("target"):
    mods = dense("bf16", TG)
    put("target_bf16_N1", timeit(mods, 1, max(5, a.reps // 2)))
    put("target_bf16_N1_c", timeit_c(mods, 1, max(5, a.reps // 2)))
    put("target_bf16_N6", timeit(mods, 6, max(5, a.reps // 2)))
    put("target_bf16_N6_c", timeit_c(mods, 6, max(5, a.reps // 2)))
    del mods; gc.collect()
if want("head"):
    for h, nm in ((1024, "draft"), (2048, "target")):
        W = torch.empty(V, h, dtype=torch.bfloat16).normal_(0, .02)
        m = [fast.FastBF16(W)]
        for N in (1, 6):
            put(f"lmhead_{nm}_N{N}", timeit(m, N, a.reps))
        for L in (4, 2):
            C = h // L
            hd = fast2.FastPQHead(dict(P=torch.randn(C, 16, L), codes=torch.randint(0, 16, (V, C), dtype=torch.uint8),
                                       scale=torch.rand(h) + 0.5), W, k=64)
            xsets = [torch.randn(h) for _ in range(8)]
            for k in (64, 256, 1024, 4096):
                hd.k = k
                ts = []
                for i in range(a.reps * 5 + 5):
                    x = xsets[i % 8]
                    t = time.perf_counter(); hd.shortlist(x); ts.append(time.perf_counter() - t)
                ts = sorted(ts[5:])
                put(f"pqhead_{nm}_L{L}_k{k}", round(ts[len(ts) // 2] * 1e3, 3))
            hd.k = 1024
            xx = torch.randn(1, h)
            ts = []
            for _ in range(a.reps + 3):
                t = time.perf_counter(); hd(xx); ts.append(time.perf_counter() - t)
            put(f"pqhead_{nm}_L{L}_k1024_dense_out", round(sorted(ts[3:])[len(ts[3:]) // 2] * 1e3, 3))
            del hd
        del m, W; gc.collect()
print(json.dumps(res, indent=1))
