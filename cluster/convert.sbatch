#!/bin/bash
#SBATCH -p sapphire,shared -c 32 --mem=64G -t 0-04:00:00
#SBATCH -o logs/%x-%j.out
# Joint-trained drafter -> lookup tables (572 calibration sequences), then the target-feature head. usage: sbatch -J glut-TAG --export=ALL,TAG=TAG convert.sbatch
source cluster/env.sh
export THREADS=32 CUDA_VISIBLE_DEVICES= BUILD_LIMIT=6000
RUN=runs/$TAG
export GLUT_HP="$(cat $RUN/hp.json)"
$PY convert/build_lut.py drafter.py $RUN | tee $RUN/convert.log | grep -v "it/s]"
grep -q '^CONVERT {"valid": true' $RUN/convert.log || { echo "== conversion invalid"; exit 1; }
$PY head/draft_feats.py $RUN/lut.pt $RUN/cache
echo "== no head"
HEAD_CACHE=$RUN/cache $PY head/eval_head.py head/head_zero.py --outdir $RUN/nohead
echo "NOHEAD $(cat $RUN/nohead/test.json)"
echo "== target-feature head"
HEAD_CACHE=$RUN/cache $PY head/eval_head.py head/head.py --outdir $RUN
echo "HEAD $(cat $RUN/test.json)"
echo "== done"
