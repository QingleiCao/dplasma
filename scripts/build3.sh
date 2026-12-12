#!/bin/bash
# usage: build3.sh <variant> <src> <precisions> [dbg]
#   configures and builds $T/cuda-<variant> from $T/src-<src> (RelWithDebInfo: -O2 -g -DNDEBUG);
#   "dbg" keeps assertions (no -DNDEBUG) and turns on PARSEC_DEBUG_PARANOID.
T=/home/qcao3/dplasma/build-pr175; v=$1; s=$2; prec=$3; dbg=$4
EXTRA=()
if [ "$dbg" = dbg ]; then
  EXTRA=(-DPARSEC_DEBUG_PARANOID=ON
         "-DCMAKE_C_FLAGS_RELWITHDEBINFO=-O2 -g" "-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-O2 -g"
         "-DCMAKE_CUDA_FLAGS_RELWITHDEBINFO=-O2 -g" "-DCMAKE_Fortran_FLAGS_RELWITHDEBINFO=-O2 -g")
fi
mkdir -p $T/cuda-$v && cd $T/cuda-$v
if [ ! -f build.ninja ]; then
  cmake -G Ninja $T/src-$s -DCMAKE_BUILD_TYPE=RelWithDebInfo "-DDPLASMA_PRECISIONS=$prec" -DBUILD_SHARED_LIBS=OFF \
    -DDPLASMA_FORCE_INTERNAL_PARSEC=ON -DDPLASMA_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_CUDA=ON \
    -DDPLASMA_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
    "-DCMAKE_CUDA_ARCHITECTURES=70;80" "${EXTRA[@]}" > $T/configure-$v.log 2>&1 || { echo "configure $v FAILED"; exit 1; }
fi
ninja -j 16 > $T/build-$v.log 2>&1 || { echo "build $v FAILED"; tail -20 $T/build-$v.log; exit 1; }
echo "build $v OK at $(date +%T): $(ls tests/testing_* | wc -l) testing binaries"
