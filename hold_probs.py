"""Cache Qwen3-1.7B next-token probabilities for the 4 held-out calibration sequences (calib[60:64]),
exactly as drafter.target_probs computes them, so the build never has to load the target next to the drafter."""
import torch, torch.nn.functional as F, lib
calib = torch.load(f"{lib.DATA}/calib_ids.pt")
tgt = lib.load_target()
with torch.no_grad():
    P = torch.stack([F.softmax(tgt(input_ids=b, use_cache=False).logits.float(), -1).half()[0] for b in calib[60:64].split(1)])
torch.save(P, f"{lib.DATA}/hold_target_probs.pt"); print("hold", P.shape)
