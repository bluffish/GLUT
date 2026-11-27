# Run from the repo root. Set GLUT_ROOT to the repo, PY to a Python with torch + transformers.
export GLUT_ROOT=${GLUT_ROOT:-$(pwd)}
export PYTHONUNBUFFERED=1 THREADS=${THREADS:-8}
cd $GLUT_ROOT
PY=${PY:-python}
