#!/bin/bash
#SBATCH -p sapphire --exclusive -c 16 --mem=96G -t 0-03:00:00
#SBATCH -o logs/%x-%j.out
# Column-split lookup kernel (decode.c lut_group): check against PyTorch, profile the draft step with the old
# (GLUT_LUTCOL=0) and new kernel, then end-to-end speculative sampling against the 8B, interleaved over rounds.
source cluster/env.sh
module load gcc/13.2.0-fasrc01 2>/dev/null || true
lscpu | grep 'Model name'
bash speed/build.sh -mno-avx512fp16
export THREADS=${THREADS:-16} TT=${THREADS:-16}
LUT="--drafter lut:runs/q_pow2/lut.pt --head pq:runs/vocab/head_lut_L2.pt"
O=runs/e2e3_col_t$THREADS.jsonl
run() { $PY speed/e2e3.py --out $O "$@" 2>&1 | grep -E "loaded|CHECK|RESULT|Error|Traceback|assert|line [0-9]"; }
prof() { $PY speed/prof.py --threads 1 4 8 16 "$@" 2>&1 | grep -E "PROF|Error|Traceback|assert|line [0-9]"; }
run --check $LUT
GLUT_LUTCOL=0 prof $LUT --tag lut_pq_old
prof $LUT --tag lut_pq_col
prof --drafter exact --head pq:runs/vocab/head_exact_L2.pt --tag exact_pq
for r in $(seq ${ROUNDS:-2}); do
  run --drafter none --tag none_r$r
  run $LUT --gamma 2 3 4 --tag lutcol_r$r
  run --drafter exact --gamma 3 4 --tag exact_r$r
done
echo "== done"
