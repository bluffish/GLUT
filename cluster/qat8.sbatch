#!/bin/bash
#SBATCH -p gpu,gpu_requeue --gres=gpu:nvidia_a100-sxm4-80gb:1 -c 8 --mem=96G -t 0-06:00:00
#SBATCH -o logs/%x-%j.out
# Step 2d: train the output tables of the last 14 layers against the new target.
source cluster/env.sh
export THREADS=8
nvidia-smi -L
$PY qat/train.py --init runs/$INIT/lut.pt --out runs/$TAG --train-tokens ${TOKENS:-4000000} --eval-every 100 --ckpt-every 100 $EXTRA 2>&1 | grep -v "it/s]"
