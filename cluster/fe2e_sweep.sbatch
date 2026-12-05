#!/bin/bash
#SBATCH -p sapphire --exclusive -c 16 --mem=160G -t 0-05:00:00
#SBATCH -o logs/%x-%j.out
# End-to-end speculative sampling against the 8B for a lookup drafter of another table shape (runs/$TAG,
# head runs/vocab_$TAG), next to the current lookup drafter (q_pow2), the exact drafter and the target alone,
# interleaved over ROUNDS rounds on a whole node. Also checks it against PyTorch and profiles its draft step.
source cluster/env.sh
module load gcc/13.2.0-fasrc01 2>/dev/null || true
lscpu | grep 'Model name'
bash speed/build.sh -mno-avx512fp16
export THREADS=${THREADS:-16} TT=${THREADS:-16}
NEW="--drafter lut:runs/$TAG/lut.pt --head pq:runs/vocab_$TAG/head_lut_L2.pt"
OLD="--drafter lut:runs/q_pow2/lut.pt --head pq:runs/vocab/head_lut_L2.pt"
O=runs/e2e3_${TAG}_t$THREADS.jsonl
run() { $PY speed/e2e3.py --out $O "$@" 2>&1 | grep -E "loaded|CHECK|RESULT|Error|Traceback|assert|line [0-9]"; }
run --check $NEW
$PY speed/prof.py --threads 16 $NEW --tag $TAG 2>&1 | grep -E "PROF|Error|Traceback"
$PY speed/prof.py --threads 16 $OLD --tag q_pow2 2>&1 | grep -E "PROF|Error|Traceback"
for r in $(seq ${ROUNDS:-3}); do
  run --drafter none --tag none_r$r
  run $NEW --gamma 2 3 4 --tag ${TAG}_r$r
  run $OLD --gamma 2 3 --tag q_pow2_r$r
  run --drafter exact --gamma 3 4 --tag exact_r$r
done
echo "== done"
