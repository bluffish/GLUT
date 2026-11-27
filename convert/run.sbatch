#!/bin/bash
#SBATCH -p sapphire,shared -c 32 --mem=180G -t 3-00:00:00
#SBATCH -o logs/%x-%j.out
# Convert the joint-trained drafter to lookup tables, then fit and score the target-feature head on it.
# usage (from the repo root): sbatch -J glut-convert --export=ALL,RUN=runs/convert convert/run.sbatch
source joint/env.sh
export THREADS=32 CUDA_VISIBLE_DEVICES=
RUN=${RUN:-runs/convert}; mkdir -p $RUN logs
$PY convert/build_lut.py drafter.py $RUN | tee $RUN/convert.log | grep -v "it/s]"
grep -q '^CONVERT {"valid": true' $RUN/convert.log || { echo "== conversion invalid"; exit 1; }
$PY head/draft_feats.py $RUN/lut.pt $RUN/cache
HEAD_CACHE=$RUN/cache $PY head/eval_head.py head/head.py --outdir $RUN
