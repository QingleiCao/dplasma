#!/bin/bash
# usage: build.sh <variant>   configures and builds $T/cpu-<variant> from $T/src-<variant>
# CPU-only, double precision, RelWithDebInfo (-O2 -g -DNDEBUG), internal PaRSEC (parsec-up = master's pin 98debcdef).
T=/home/qcao3/dplasma/build-getrf18; v=$1
mkdir -p $T/cpu-$v && cd $T/cpu-$v
if [ ! -f build.ninja ]; then
  cmake -G Ninja $T/src-$v -DCMAKE_BUILD_TYPE=RelWithDebInfo -DDPLASMA_PRECISIONS=d -DBUILD_SHARED_LIBS=OFF \
    -DDPLASMA_FORCE_INTERNAL_PARSEC=ON -DDPLASMA_GPU_WITH_CUDA=OFF -DPARSEC_GPU_WITH_CUDA=OFF \
    -DDPLASMA_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
    > $T/configure-$v.log 2>&1 || { echo "configure $v FAILED"; exit 1; }
fi
ninja -j 16 > $T/build-$v.log 2>&1 || { echo "build $v FAILED"; tail -20 $T/build-$v.log; exit 1; }
echo "build $v OK: $(ls tests/testing_d* | wc -l) testing binaries"
