#!/bin/bash
#SBATCH -p sapphire,shared -c 16 --mem=96G -t 3-00:00:00
#SBATCH -o logs/%x-%j.out
# usage: sbatch -J glut-cv_TAG --export=ALL,TAG=.. convert.sbatch
source joint/env.sh
export THREADS=16 CUDA_VISIBLE_DEVICES=
$PY joint/convert.py $TAG
