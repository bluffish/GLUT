#!/bin/bash
# Build the CPU kernels. usage: speed/build.sh [extra gcc flags, e.g. -mprefer-vector-width=512]
set -e
cd "$(dirname "$0")"
FLAGS="-O3 -march=native -fopenmp -shared -fPIC $*"
gcc $FLAGS kernels.c -o libk.so
gcc $FLAGS kernels.c kernels2.c -o libk2.so -lm
gcc $FLAGS kernels.c kernels2.c decode.c -o libk3.so -lm
echo "built libk.so libk2.so libk3.so with: $FLAGS"
