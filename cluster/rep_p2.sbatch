#!/bin/bash
#SBATCH -p sapphire,shared -c 16 --mem=32G -t 0-03:00:00
#SBATCH -o logs/%x-%j.out
# Phase 2 loop best (drafter_best_p2.py) with the phase 1-2 evaluator, both unchanged.
source cluster/env.sh
export THREADS=16 CUDA_VISIBLE_DEVICES=
cd rep_p2 && mkdir -p out
$PY run_eval.py drafter_best_p2.py --outdir out --test
echo "TEST $(cat out/test.json)"
