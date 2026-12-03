#!/bin/bash
#SBATCH -p sapphire --exclusive -c 16 --mem=64G -t 0-01:00:00
#SBATCH -o logs/%x-%j.out
# Where a draft step's time goes (speed/prof.py): lookup drafter and exact drafter, 1 to 16 threads, whole node.
source cluster/env.sh
module load gcc/13.2.0-fasrc01 2>/dev/null || true
lscpu | grep -E 'Model name|^CPU\(s\)|NUMA node\(s\)'
bash speed/build.sh -mno-avx512fp16
TH="1 2 4 8 16"
run() { $PY speed/prof.py --threads $TH "$@" 2>&1 | grep -E "PROF|Error|Traceback|assert|line [0-9]"; }
run --drafter lut:runs/q_pow2/lut.pt --head pq:runs/vocab/head_lut_L2.pt --tag lut_pq
run --drafter exact --tag exact
run --drafter exact --head pq:runs/vocab/head_exact_L2.pt --tag exact_pq
echo "== done"
