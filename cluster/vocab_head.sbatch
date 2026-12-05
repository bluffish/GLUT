#!/bin/bash
#SBATCH -p gpu,gpu_requeue --gres=gpu:nvidia_a100-sxm4-80gb:1 -c 8 --mem=96G -t 0-01:00:00
#SBATCH -o logs/%x-%j.out
# Lookup output head (vocab/run.py, L=2, 1024-token shortlist) for the lookup drafter runs/$TAG/lut.pt.
# Writes runs/vocab_$TAG/head_lut_L2.pt.
source cluster/env.sh
export THREADS=8
$PY vocab/run.py --drafter runs/$TAG/lut.pt --Ls 2 --ks 1024 --out runs/vocab_$TAG 2>&1 | grep -v "it/s]"
ls -la runs/vocab_$TAG
