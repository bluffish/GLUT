# Copy to cluster/env.sh and edit. Every cluster/*.sbatch sources it and is submitted from the repo root
# (logs go to logs/). Set the Slurm account with SBATCH_ACCOUNT if your cluster needs one.
export GLUT_ROOT=$(pwd)                 # this repo
export GLUT_TARGET=Qwen/Qwen3-1.7B      # Qwen/Qwen3-8B for the larger pair (pair/, *8*.sbatch)
export HF_HOME=$HOME/.cache/huggingface
export HF_HUB_OFFLINE=1                 # after download.sbatch has fetched the models
export PYTHONUNBUFFERED=1
export FEAT_SRC=$GLUT_ROOT/feat/cache   # feature caches built for the 1.7B target (feat/, joint/extract*.py)
export RUNS17=$GLUT_ROOT                # checkout holding the runs made against the 1.7B (ceil.sbatch reads them)
cd $GLUT_ROOT
PY=${PY:-python}
