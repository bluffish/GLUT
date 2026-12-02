#!/bin/bash
# Build the CPU kernels. usage: speed/build.sh [extra gcc flags, e.g. -mprefer-vector-width=512]
set -e
cd "$(dirname "$0")"
FLAGS="-O3 -march=native -fopenmp -shared -fPIC $*"
gcc $FLAGS kernels.c -o libk.so
gcc $FLAGS kernels.c kernels2.c -o libk2.so -lm
# decode.c is compiled on its own so DEC_FLAGS (e.g. -mprefer-vector-width=512) apply to it and not to the projection kernels
gcc -O3 -march=native -fopenmp -fPIC $* -c kernels.c -o /tmp/k1.o
gcc -O3 -march=native -fopenmp -fPIC $* -c kernels2.c -o /tmp/k2.o
gcc -O3 -march=native -fopenmp -fPIC $* $DEC_FLAGS -c decode.c -o /tmp/dec.o
gcc -fopenmp -shared /tmp/k1.o /tmp/k2.o /tmp/dec.o -o libdec.so -lm
echo "built libk.so libk2.so libdec.so with: $FLAGS"
