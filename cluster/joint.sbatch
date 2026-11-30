#!/bin/bash
#SBATCH -p gpu,gpu_requeue --gres=gpu:nvidia_a100-sxm4-80gb:1 -c 8 --mem=128G -t 0-04:00:00
#SBATCH -o logs/%x-%j.out
# Step 2b: joint fine-tuning of the dense drafter toward the new target, with the settings of the original run d_j0
# (rank-16 LoRA on every projection, RMSNorm gains, no target features).
source cluster/env.sh
export THREADS=8 TAG=d_j0 DENSE=1 NOFEAT=1 POINTS=0,7,14,21 RANK=16 NORMS=1 STEPS=3000 LR=1e-4 BS=8 NTRAIN=100000 TRS=calib,extra,extra2,extra3
nvidia-smi -L
$PY joint/train.py 2>&1 | grep -v "it/s]"
