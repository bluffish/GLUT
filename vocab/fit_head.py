"""Fit and save the lookup output head for one drafter on the CPU (vocab/run.py needs a GPU and also
scores the head; this only fits it). Same head as run.py saves: chunk length L, rescaled by the rms of
each hidden dimension on the calibration text. The drafter model is lib.DRAFT (set GLUT_DRAFT).

Usage: python vocab/fit_head.py exact runs/vocab/head_exact17_L2.pt
       python vocab/fit_head.py runs/lut17.pt runs/vocab/head_lut17_L2.pt [L]
"""
import os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib, xlib
from vocab import pq

spec, out = sys.argv[1], sys.argv[2]
L = int(sys.argv[3]) if len(sys.argv) > 3 else 2
torch.set_num_threads(int(os.environ.get("THREADS", "16")))
torch.manual_seed(0)
t0 = time.time()
model = (lib.load_draft() if spec == "exact" else xlib.load_lut(spec)).eval()
cal = torch.load(f"{lib.DATA}/calib_ids.pt")
d = model.config.hidden_size
with torch.no_grad():
    sq = sum(model.model(input_ids=cal[i:i + 4]).last_hidden_state.float().reshape(-1, d).pow(2).sum(0) for i in range(0, cal.shape[0], 4))
scale = (sq / cal.numel()).sqrt()
W = model.lm_head.weight.detach().float()
P, codes = pq.fit_pq(W, L, scale)
err = ((pq.decode(P, codes) / scale - W) * scale).pow(2).sum() / (W * scale).pow(2).sum()
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
torch.save(dict(P=P, codes=codes, scale=scale, L=L), out)
print(f"HEAD {lib.DRAFT} {spec} L={L}: {W.shape[0] * (d // L) / 2 / 1e6:.1f} MB scanned per token, "
      f"hidden-weighted relative error {err.item():.4f} ({time.time() - t0:.0f}s) -> {out}", flush=True)
