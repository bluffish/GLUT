#!/bin/bash
#SBATCH -p sapphire --exclusive -c 16 --mem=96G -t 0-04:00:00
#SBATCH -o logs/%x-%j.out
# Fused decoder (speed/decode.c via speed/e2e3.py): check against PyTorch, then wall-clock speculative
# sampling against the 8B on a whole node (no other jobs sharing memory bandwidth), the configurations
# interleaved over ROUNDS rounds so drift over the job hits all of them alike. THREADS kernel threads.
source cluster/env.sh
module load gcc/13.2.0-fasrc01 2>/dev/null || true
lscpu | grep 'Model name'
bash speed/build.sh -mno-avx512fp16      # old binutils on the cluster reject AVX512-FP16 instructions
export THREADS=${THREADS:-16} TT=${THREADS:-16}
O=runs/e2e3_t$THREADS.jsonl
run() { $PY speed/e2e3.py --out $O "$@" 2>&1 | grep -E "loaded|CHECK|RESULT|Error|Traceback|assert|line [0-9]"; }
LUT="--drafter lut:runs/q_pow2/lut.pt --head pq:runs/vocab/head_lut_L2.pt"
DENSE="--drafter dense:joint/runs/d_j0/ckpt.pt --head pq:runs/vocab/head_exact_L2.pt"
run --check $LUT
run --check --drafter exact
for r in $(seq ${ROUNDS:-3}); do
  run --drafter none --tag none_r$r
  run $LUT --gamma 2 3 --tag lut8_int_pq_r$r
  run --drafter exact --gamma 3 4 --tag exact_r$r
  run $DENSE --gamma 4 5 --tag dense8_pq_r$r
done
GLUT_TARGET=Qwen/Qwen3-1.7B run --drafter none --tag t17_none
GLUT_TARGET=Qwen/Qwen3-1.7B run $LUT --gamma 1 2 --tag t17_lut8_int_pq
GLUT_TARGET=Qwen/Qwen3-1.7B run --drafter exact --gamma 1 2 --tag t17_exact
GLUT_TARGET=Qwen/Qwen3-1.7B run --drafter none --tag t17_none_end
echo "== done"
