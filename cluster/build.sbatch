#!/bin/bash
#SBATCH -p test -c 4 --mem=8G -t 0-00:20:00
#SBATCH -o logs/%x-%j.out
source cluster/env.sh
module load gcc/13.2.0-fasrc01 2>/dev/null || true
gcc --version | head -1; lscpu | grep 'Model name'
bash speed/build.sh -mno-avx512fp16 && ls -la speed/*.so && THREADS=4 $PY speed/test2.py 2>&1 | tail -5
