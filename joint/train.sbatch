#!/bin/bash
#SBATCH -p gpu,gpu_h200,gpu_requeue --gres=gpu:1 -c 8 --mem=128G -t 3-00:00:00
#SBATCH -o logs/%x-%j.out
# usage: sbatch -J glut-TAG --export=ALL,TAG=..,POINTS=..,RANK=..,NORMS=..,STEPS=..,BS=..,TRS=.. train.sbatch
source joint/env.sh
nvidia-smi -L
$PY joint/train.py
