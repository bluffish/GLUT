#!/bin/bash
#SBATCH -p gpu,gpu_requeue --gres=gpu:nvidia_a100-sxm4-80gb:1 -c 8 --mem=48G -t 0-01:00:00
#SBATCH -o logs/%x-%j.out
# Drafter-alone acceptance on val, test, valbig (64 seqs) and testbig (128 seqs). usage: sbatch -J glut-score --export=ALL,TAGS="a b c" score.sbatch
source cluster/env.sh
export THREADS=8
nvidia-smi -L
for t in $TAGS; do
  [ -f runs/$t/score.json ] && { echo "have $t"; continue; }
  $PY qat/score.py runs/$t/lut.pt --out runs/$t/score.json 2>&1 | grep -v "it/s]" | sed "s/^SCORE lut/SCORE $t/"
done
