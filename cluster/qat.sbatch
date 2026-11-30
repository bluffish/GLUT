#!/bin/bash
#SBATCH -p gpu,gpu_requeue --gres=gpu:nvidia_a100-sxm4-80gb:1 -c 8 --mem=64G -t 0-04:00:00
#SBATCH -o logs/%x-%j.out
# Train the output tables of the last 14 layers of a converted drafter against the target (qat/train.py).
# usage: sbatch -J glut-TAG --export=ALL,INIT=run_with_lut,TAG=TAG[,EXTRA="--lr 0.02"] qat.sbatch
source cluster/env.sh
export THREADS=8
nvidia-smi -L
$PY qat/train.py --init runs/$INIT/lut.pt --out runs/$TAG --train-tokens ${TOKENS:-4000000} --eval-every 100 --ckpt-every 100 $EXTRA 2>&1 | grep -v "it/s]"
