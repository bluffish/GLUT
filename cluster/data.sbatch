#!/bin/bash
#SBATCH -p sapphire,shared -c 8 --mem=48G -t 0-02:00:00
#SBATCH -o logs/%x-%j.out
# Extra data sets for the extensions (xlib.build_data) and cached target probabilities for the held-out calibration sequences.
source cluster/env.sh
export THREADS=8 CUDA_VISIBLE_DEVICES=
$PY xlib.py
ls -la data/
