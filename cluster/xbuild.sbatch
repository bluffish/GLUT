#!/bin/bash
#SBATCH -p sapphire,shared -c 32 --mem=64G -t 0-03:00:00
#SBATCH -o logs/%x-%j.out
# EXTENSIONS.md's starting drafter: base weights, 572 calibration sequences, power-of-two table steps (xbuild.py).
source cluster/env.sh
export THREADS=32 CUDA_VISIBLE_DEVICES=
mkdir -p runs/$TAG
$PY xbuild.py runs/$TAG/lut.pt 512 pow2 2>&1 | grep -v "it/s]"
