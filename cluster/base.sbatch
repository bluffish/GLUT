#!/bin/bash
#SBATCH -p sapphire,shared -c 16 --mem=32G -t 0-03:00:00
#SBATCH -o logs/%x-%j.out
# Base-weights conversion (60 calibration sequences) with the merged drafter.py. usage: sbatch -J glut-TAG --export=ALL,TAG=TAG base.sbatch
source cluster/env.sh
export THREADS=16 CUDA_VISIBLE_DEVICES= GLUT_TEST=1
RUN=runs/$TAG
export GLUT_HP="$(cat $RUN/hp.json)"
$PY run_eval.py drafter.py --outdir $RUN
echo "TEST $(cat $RUN/test.json)"
