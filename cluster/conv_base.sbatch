#!/bin/bash
#SBATCH -p sapphire -c 64 --mem=256G -t 0-10:00:00
#SBATCH -o logs/%x-%j.out
# Lookup conversion (no acceptance training) of a released model's weights: GLUT_DRAFT (default Qwen/Qwen3-0.6B),
# drafter.py build, power-of-two table steps. Writes runs/$TAG/lut.pt.
# Example: GLUT_DRAFT=Qwen/Qwen3-1.7B TAG=c17_base sbatch -J glut8-c17 cluster/conv_base.sbatch
source cluster/env.sh
export THREADS=64 CUDA_VISIBLE_DEVICES= BUILD_LIMIT=${BUILD_LIMIT:-30000} POW2=1 BASE=1
RUN=runs/$TAG; mkdir -p $RUN
echo "drafter ${GLUT_DRAFT:-Qwen/Qwen3-0.6B} -> $RUN"
$PY convert/build_lut.py drafter.py $RUN 2>&1 | tee $RUN/convert.log | grep -E "^\[seq\] layer|^built|^CONVERT|Traceback|Error"
