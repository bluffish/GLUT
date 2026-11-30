"""Correctness of kernels2.c against the PyTorch definitions (random data).
  lut2_fwd   vs lib.LUTLinear.forward on pow2-format tables (and code reuse across projections)
  pqhead_*   vs vocab/pq.py: uint8 tables, uint16 scores, shortlist, exact logits"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib, xlib, fast, fast2
from vocab import pq
torch.manual_seed(0)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, detail, flush=True)


for d, m in ((1024, 2048), (2048, 1024), (3072, 1024), (1024, 3072)):
    C, K, L = d // 4, 16, 4
    T = torch.randn(C, K, m) * torch.rand(C, 1, 1).pow(4) * torch.rand(1, 1, m)      # codebook steps spread over many octaves
    mod = lib.LUTLinear(torch.randn(C, K, L), T, bits=8, bias=torch.randn(m))
    xlib.requant(mod, pow2=True)
    nsh = len(torch.log2(mod.s.max() / mod.s).round().unique())
    for N in (1, 3, 6):
        x = torch.randn(N, d)
        ref = mod(x)
        new, old = fast2.FastLUT2(mod, share=False, mode="int")(x), fast.FastLUT(mod)(x)
        newf = fast2.FastLUT2(mod, share=False, mode="float")(x)
        e_new = (new - ref).abs().max().item() / ref.abs().max().item()
        e_newf = (newf - ref).abs().max().item() / ref.abs().max().item()
        e_old = (old - ref).abs().max().item() / ref.abs().max().item()
        check(f"lut2_fwd d={d} m={m} N={N} ({nsh} shifts)", e_new < 1e-4 and e_newf < 1e-4,
              f"rel err int {e_new:.2e}, float {e_newf:.2e}, old kernel {e_old:.2e}")
    modf = lib.LUTLinear(torch.randn(C, K, L), T, bits=8, bias=torch.randn(m))          # arbitrary steps
    x = torch.randn(2, d)
    ef = (fast2.FastLUT2(modf, share=False, mode="float")(x) - modf(x)).abs().max().item() / modf(x).abs().max().item()
    check(f"lut2f_fwd, per-codebook steps d={d} m={m}", ef < 1e-4, f"rel err {ef:.2e}")
    a, b = fast2.FastLUT2(mod, share=True, mode="int"), fast2.FastLUT2(mod, share=True, mode="int")
    x = torch.randn(1, d)
    ya = a(x); yb = b(x)
    check(f"shared codes d={d}", torch.equal(ya, yb) and b.enc is a.enc and a.enc.x is x)
    y2 = b(torch.randn(1, d))
    check(f"shared codes refresh d={d}", not torch.equal(y2, yb))

V, d = 151936, 1024
W = (torch.randn(V, d) * 0.05).to(torch.bfloat16)
scale = torch.rand(d) + 0.5
for L in (8, 4, 2):
    C = d // L
    P = torch.randn(C, 16, L)
    codes = torch.randint(0, 16, (V, C), dtype=torch.uint8)
    head = fast2.FastPQHead(dict(P=P, codes=codes, scale=scale), W, k=64)
    OH = pq.onehot_codes(codes)
    worst_lut = worst_score = 0
    overlap, lg_err = [], 0.0
    for t in range(4):
        h = torch.randn(d) * (torch.rand(d) * 3)
        idx, lg = head.shortlist(h.contiguous())
        lut8 = pq.quant_luts(pq.luts(h[None], P, scale))[0]                  # C,16
        worst_lut = max(worst_lut, (head.lut8.view(C, 16).float() - lut8).abs().max().item())
        # scores from the kernel's own uint8 tables must match exactly
        sc = (head.lut8.float().view(1, -1) @ OH)[0]
        got = torch.from_numpy(head.score.numpy().view("uint16").astype("int64"))[:V].float()
        worst_score = max(worst_score, (got - sc).abs().max().item())
        kth = sc.topk(64).values[-1]
        check_set = set(idx.tolist())
        overlap.append(all(sc[i] >= kth for i in check_set) and len(check_set) == 64 and (sc > kth).sum().item() <= 64
                       and all(i in check_set for i in (sc > kth).nonzero()[:, 0].tolist()))
        exact = W.float()[idx.long()] @ h
        lg_err = max(lg_err, (lg - exact).abs().max().item() / exact.abs().max().item())
    check(f"pqhead L={L}: uint8 tables", worst_lut <= 1, f"max |diff| {worst_lut:.0f} (1 = rounding of the float tables)")
    check(f"pqhead L={L}: scan", worst_score == 0, f"max |score diff| {worst_score:.0f}")
    check(f"pqhead L={L}: top-64", all(overlap))
    check(f"pqhead L={L}: exact logits", lg_err < 1e-4, f"rel err {lg_err:.2e}")
    out = head(h[None, None].to(torch.float32))
    check(f"pqhead L={L}: forward", out.shape == (1, 1, V) and torch.isfinite(out).sum().item() == 64)
print("ALL PASS" if ok else "SOME FAILED")
