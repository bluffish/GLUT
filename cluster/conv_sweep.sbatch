#!/bin/bash
#SBATCH -p sapphire -c 64 --mem=256G -t 0-10:00:00
#SBATCH -o logs/%x-%j.out
# Lookup conversion of the 8B-trained 0.6B (joint run d_j0) with other table shapes, outside the course's
# byte-budget and storage limits: HP is a drafter.py override, e.g. HP='{"L": 4, "K": 64}'. Writes runs/$TAG/lut.pt.
# Example: TAG=c8_l4k64 HP='{"L": 4, "K": 64}' sbatch -J glut8-k64 cluster/conv_sweep.sbatch
source cluster/env.sh
export THREADS=64 CUDA_VISIBLE_DEVICES= BUILD_LIMIT=${BUILD_LIMIT:-30000} POW2=1 NOLIMIT=1 GLUT_HP="$HP"
RUN=runs/$TAG; mkdir -p $RUN
echo "HP $HP -> $RUN"
$PY convert/build_lut.py drafter.py $RUN 2>&1 | tee $RUN/convert.log | grep -E "^\[hp\]|^built|^CONVERT|Traceback|Error"
