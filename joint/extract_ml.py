"""EAGLE-3-style multi-layer target features: Qwen3-1.7B residual stream after layers 2, 14, 25
(low / mid / high, as in EAGLE-3: 2, L/2, L-3), fp16, per split -> feat/cache/{s}_ml.pt  [S,256,3,2048]."""
import sys, os, time, torch
R = os.environ.get("GLUT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R); os.chdir(R)
import lib
LAYERS = (3, 15, 26)   # hidden_states index = output of layer idx-1
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = f"{R}/feat/cache"; t0 = time.time()
with torch.no_grad():
    tgt = lib.load_target(torch.bfloat16).to(DEV)
    for s in sys.argv[1:]:
        if os.path.exists(f"{OUT}/{s}_ml.pt"): continue
        ids = torch.load(f"{OUT}/{s}_target.pt", mmap=True)["ids"]
        H = torch.empty(ids.shape[0], ids.shape[1], 3, 2048, dtype=torch.float16)
        for i in range(0, ids.shape[0], 16):
            hs = tgt.model(input_ids=ids[i:i + 16].to(DEV), output_hidden_states=True).hidden_states
            H[i:i + 16] = torch.stack([hs[j] for j in LAYERS], 2).clamp(-65000, 65000).half().cpu()
        torch.save(H, f"{OUT}/{s}_ml.pt"); print(s, tuple(H.shape), round(time.time() - t0), flush=True)
