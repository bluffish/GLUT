#!/bin/bash
#SBATCH -p gpu --gres=gpu:1 -c 8 --mem=128G -t 03:00:00
#SBATCH -J glut-extract -o logs/%x-%j.out
source joint/env.sh
nvidia-smi -L
$PY joint/extract_ml.py val2 test2 test val calib extra extra2 || exit 1
NAME=extra3 NBIG=4608 $PY joint/extract_big.py
