#!/bin/bash
#SBATCH -p gpu,gpu_requeue --gres=gpu:nvidia_a100-sxm4-80gb:1 -c 8 --mem=96G -t 0-02:00:00
#SBATCH -o logs/%x-%j.out
# Acceptance against GLUT_TARGET (set in env.sh) of drafters on top of GLUT_DRAFT (pair/score_pair.py).
# Example: GLUT_DRAFT=Qwen/Qwen3-1.7B OUT=runs/pair8_17.json SPECS="exact17=exact" sbatch -J glut8-s17 cluster/score_pair.sbatch
source cluster/env.sh
export THREADS=8
echo "drafter ${GLUT_DRAFT:-Qwen/Qwen3-0.6B} target $GLUT_TARGET"
$PY pair/score_pair.py $OUT $SPECS --sets ${SETS:-valbig testbig} 2>&1 | grep -v "it/s]"
