#!/bin/bash
#SBATCH -p gpu,gpu_requeue --gres=gpu:nvidia_a100-sxm4-80gb:1 -c 8 --mem=96G -t 0-02:00:00
#SBATCH -o logs/%x-%j.out
# Step 1: acceptance of the exact and the current drafters (all trained against the 1.7B) against larger targets.
source cluster/env.sh
export THREADS=8
$PY - <<'PYEOF'
import torch, os
for s in ("val2", "test2"):
    dst = f"data/{s}_ids.pt"
    if not os.path.exists(dst):
        torch.save(torch.load(os.environ["FEAT_SRC"] + "/%s_target.pt" % s, mmap=True)["ids"].clone(), dst)
PYEOF
for T in Qwen/Qwen3-8B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-14B; do
  o=runs/ceiling_$(basename $T).json
  [ -f $o ] && continue
  GLUT_TARGET=$T $PY pair/score_pair.py $o exact=exact dense17=dense:$RUNS17/joint/runs/d_j0/ckpt.pt lut17=$RUNS17/runs/q_default/lut.pt lut17b=$RUNS17/runs/q_b16_had/lut.pt --sets valbig testbig val2 test2 2>&1 | grep -v "it/s]"
done
