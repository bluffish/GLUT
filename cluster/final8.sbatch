#!/bin/bash
#SBATCH -p gpu,gpu_requeue --gres=gpu:nvidia_a100-sxm4-80gb:1 -c 8 --mem=96G -t 0-02:00:00
#SBATCH -o logs/%x-%j.out
# Acceptance against the 8B of every stage of the retrained pipeline, and the lookup output heads.
source cluster/env.sh
export THREADS=8
$PY pair/score_pair.py runs/pair8.json exact=exact dense8=dense:joint/runs/d_j0/ckpt.pt conv8=runs/c_pow2/lut.pt lut8=runs/q_pow2/lut.pt 2>&1 | grep -v "it/s]"
$PY vocab/run.py --drafter exact --drafter runs/q_pow2/lut.pt --Ls 2 --ks 1024 --out runs/vocab 2>&1 | grep -v "it/s]"
ls -la runs/vocab
