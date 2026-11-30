#!/bin/bash
#SBATCH -p sapphire,shared -c 32 --mem=64G -t 0-02:00:00
#SBATCH -o logs/%x-%j.out
# Target-feature head on a saved lookup drafter (runs/TAG/lut.pt). usage: sbatch -J glut-head-TAG --export=ALL,TAG=TAG head.sbatch
source cluster/env.sh
export THREADS=32 CUDA_VISIBLE_DEVICES=
RUN=runs/$TAG
[ -f $RUN/cache/extra2_draft.pt ] || $PY head/draft_feats.py $RUN/lut.pt $RUN/cache
echo "== no head"
[ -f $RUN/nohead/test.json ] || HEAD_CACHE=$RUN/cache $PY head/eval_head.py head/head_zero.py --outdir $RUN/nohead
echo "NOHEAD $(cat $RUN/nohead/test.json)"
echo "== target-feature head"
HEAD_CACHE=$RUN/cache $PY head/eval_head.py head/head.py --outdir $RUN
echo "HEAD $(cat $RUN/test.json)"
echo "== done"
