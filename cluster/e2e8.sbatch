#!/bin/bash
#SBATCH -p sapphire -c 16 --mem=96G -t 0-05:00:00
#SBATCH -o logs/%x-%j.out
# Wall-clock speculative sampling on CPU against the 8B (speed/e2e2.py), 8 kernel threads. PART=a or b; each part times the target alone first.
source cluster/env.sh
lscpu | grep 'Model name'
export THREADS=8 TT=8
O=runs/e2e8_$PART.jsonl
run() { $PY speed/e2e2.py --np 16 --new 64 --out $O "$@" 2>&1 | grep -E "RESULT|Error|Traceback|assert"; }
run --drafter none --tag none
if [ "$PART" = a ]; then
  run --drafter exact --gamma 2 3 4 5 --tag exact
  run --drafter exact --head pq:runs/vocab/head_exact_L2.pt --k 1024 --gamma 3 4 5 --tag exact_pq
  GLUT_TARGET=Qwen/Qwen3-1.7B run --drafter none --tag t17_none
  GLUT_TARGET=Qwen/Qwen3-1.7B run --drafter exact --gamma 1 --tag t17_exact
else
  run --drafter lut2 --mode int --lut runs/q_pow2/lut.pt --head pq:runs/vocab/head_lut_L2.pt --k 1024 --gamma 2 3 4 5 --tag lut8_int_pq
  run --drafter exact --dense joint/runs/d_j0/ckpt.pt --head pq:runs/vocab/head_exact_L2.pt --k 1024 --gamma 3 4 5 6 --tag dense8_pq
  run --drafter q2 --gamma 1 --tag q2_rtn
fi
run --drafter none --tag none_end
echo "== done"
