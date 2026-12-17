#!/bin/bash
# usage: build.sh <before|after|before-null|after-null> [ninja target]
# Release, s;d, CUDA 70;80;90 (V100, A100, H100), static, internal PaRSEC = the parsec symlink (98debcdef, ICLDisco master 0fcf0f73's pin).
T=/home/qcao3/dplasma/build-combo; v=$1
mkdir -p $T/cuda-$v && cd $T/cuda-$v
{ echo "src $(git -C $T/src-$v rev-parse HEAD)"; echo "src-diff $(git -C $T/src-$v diff --stat HEAD | tail -1)"; echo "parsec $(git -C $T/src-$v/parsec rev-parse HEAD)"; echo "host $(hostname) $(date -u +%FT%TZ)"; } > $T/logs/build-$v.rev
if [ ! -f build.ninja ]; then
  cmake -G Ninja $T/src-$v -DCMAKE_BUILD_TYPE=Release "-DDPLASMA_PRECISIONS=s;d" -DBUILD_SHARED_LIBS=OFF \
    -DDPLASMA_FORCE_INTERNAL_PARSEC=ON -DDPLASMA_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_CUDA=ON \
    -DDPLASMA_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
    "-DCMAKE_CUDA_ARCHITECTURES=70;80;90" "-DMPIEXEC_PREFLAGS=--bind-to;none;--oversubscribe" \
    > $T/logs/configure-$v.log 2>&1 || { echo "configure $v FAILED"; exit 1; }
fi
nice -n 5 ninja -j 16 $2 > $T/logs/build-$v.log 2>&1 || { echo "build $v FAILED"; tail -20 $T/logs/build-$v.log; exit 1; }
echo "build $v OK at $(date -u +%T): $(ls tests/testing_* | wc -l) testing binaries" | tee -a $T/logs/build-$v.rev
