"""Per-token weight-streaming time for each drafter format and the target.
Real sizes (28 layers x 7 projections + lm_head), random weights (speed does not depend on values)."""
import sys, time, json, torch, gc
sys.path.insert(0, 'speed'); sys.path.insert(0, '.')
import fast, lib
torch.manual_seed(0)
V = 151936
def shapes(h, i, q, kv):
    return [(h, q), (h, kv), (h, kv), (q, h), (h, i), (h, i), (i, h)]
DR = shapes(1024, 3072, 2048, 1024) * 28
TG = shapes(2048, 6144, 2048, 1024) * 28

def timeit(mods, d0, N, reps=20):
    xs = {}
    for m in mods:
        k = getattr(m, 'd', None) or m.C * m.L
        xs.setdefault(k, torch.randn(N, k))
    for _ in range(3):
        for m in mods: m(xs[m.d if hasattr(m, 'd') else m.C * m.L])
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        for m in mods: m(xs[m.d if hasattr(m, 'd') else m.C * m.L])
        ts.append(time.perf_counter() - t)
    ts.sort(); return ts[len(ts) // 2] * 1e3

def build(kind, shp):
    out = []
    for d, m in shp:
        if kind == 'bf16': out.append(fast.FastBF16(torch.empty(m, d, dtype=torch.bfloat16).normal_(0, .02)))
        elif kind in ('q2', 'q3', 'q4'):
            b = int(kind[1]); bb = 4 if b == 3 else b       # 3-bit timed via 4-bit layout is unfair; skip packing for 3
            out.append(fast.FastQ(torch.randn(m, d) * .02, b, 128))
        elif kind == 'lut':
            C, K, L = d // 4, 16, 4
            mod = lib.LUTLinear.__new__(lib.LUTLinear); torch.nn.Module.__init__(mod)
            mod.C, mod.K, mod.L, mod.m, mod.bits, mod.had = C, K, L, m, 8, 0
            mod.P = torch.randn(C, K, L); mod.Tq = torch.randint(-127, 127, (C, K, m), dtype=torch.int8)
            mod.s = torch.rand(C); mod.r = torch.rand(m); mod.bias = torch.randn(m); mod.in_scale = None
            out.append(fast.FastLUT(mod))
    return out

res = {}
for name, kind, shp in [('draft_bf16', 'bf16', DR), ('draft_lut', 'lut', DR), ('draft_q2', 'q2', DR),
                        ('draft_q4', 'q4', DR), ('target_bf16', 'bf16', TG)]:
    mods = build(kind, shp)
    for N in (1, 6):
        res[f'{name}_N{N}'] = round(timeit(mods, None, N), 2)
    print(name, res[f'{name}_N1'], res[f'{name}_N6'], flush=True)
    del mods; gc.collect()
for h, nm in ((1024, 'draft'), (2048, 'target')):
    m = [fast.FastBF16(torch.empty(V, h, dtype=torch.bfloat16).normal_(0, .02))]
    for N in (1, 6): res[f'lmhead_{nm}_N{N}'] = round(timeit(m, None, N), 2)
    print('lm_head', nm, res[f'lmhead_{nm}_N1'], res[f'lmhead_{nm}_N6'], flush=True)
    del m; gc.collect()
json.dump(res, open('speed/kernels.json', 'w'), indent=1)
