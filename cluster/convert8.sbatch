#!/bin/bash
#SBATCH -p sapphire,shared -c 32 --mem=96G -t 0-04:00:00
#SBATCH -o logs/%x-%j.out
# Steps 2c and 3: lookup conversion of the retrained drafter (572 calibration sequences, default options,
# power-of-two table steps so the integer kernel can run it).
source cluster/env.sh
export THREADS=32 CUDA_VISIBLE_DEVICES= BUILD_LIMIT=6000 POW2=${POW2:-1}
RUN=runs/$TAG; mkdir -p $RUN
$PY convert/build_lut.py drafter.py $RUN | tee $RUN/convert.log | grep -v "it/s]"
