#!/bin/bash
#SBATCH -p gpu,gpu_requeue --gres=gpu:nvidia_a100-sxm4-80gb:1 -c 8 --mem=96G -t 0-02:00:00
#SBATCH -o logs/%x-%j.out
# Step 2a: the new target's top-k probabilities on the joint-training and evaluation splits.
source cluster/env.sh
export THREADS=8
$PY pair/extract_target.py $FEAT_SRC 2>&1 | grep -v "it/s]"
ls -la feat/cache | grep -v mlc
