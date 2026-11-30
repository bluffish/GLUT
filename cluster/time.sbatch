#!/bin/bash
#SBATCH -p sapphire -c 16 --mem=96G -t 0-04:00:00
#SBATCH -o logs/%x-%j.out
# Step 1: wall-clock speculative sampling on CPU with the exact drafter (speed/e2e2.py), 8 kernel threads.
source cluster/env.sh
module load gcc/13.2.0-fasrc01 2>/dev/null || true
gcc --version | head -1; lscpu | grep 'Model name'
bash speed/build.sh
export THREADS=8 TT=8
O=runs/e2e_ceiling.jsonl
GLUT_TARGET=Qwen/Qwen3-1.7B $PY speed/e2e2.py --drafter none --np 16 --new 64 --out $O --tag t17_none 2>&1 | grep RESULT
GLUT_TARGET=Qwen/Qwen3-1.7B $PY speed/e2e2.py --drafter exact --gamma 1 2 --np 16 --new 64 --out $O --tag t17_exact 2>&1 | grep RESULT
$PY speed/e2e2.py --drafter none --np 16 --new 64 --out $O --tag t8_none 2>&1 | grep -E "RESULT|Error|Traceback"
$PY speed/e2e2.py --drafter exact --gamma 1 2 3 4 5 --np 16 --new 64 --out $O --tag t8_exact 2>&1 | grep -E "RESULT|Error|Traceback"
echo "== done"
