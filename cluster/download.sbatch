#!/bin/bash
#SBATCH -p test -c 4 --mem=8G -t 0-02:00:00
#SBATCH -o logs/%x-%j.out
source cluster/env.sh
for m in Qwen/Qwen3-8B Qwen/Qwen3-4B Qwen/Qwen3-14B; do
  echo "== $m $(date +%T)"; hf download $m > /dev/null && echo "ok $m $(date +%T)" || echo "FAILED $m"
done
du -sh $HF_HOME/hub/models--Qwen--*
