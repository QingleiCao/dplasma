#!/bin/bash
set -e
for s in base pr; do
  cmake -S src-$s -B build-$s -DCMAKE_BUILD_TYPE=Release -DDPLASMA_PRECISIONS="d;z" \
    -DPARSEC_GPU_WITH_CUDA=OFF -DDPLASMA_GPU_WITH_CUDA=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
    -DPARSEC_PROF_TRACE=OFF > build-$s.cmake.log 2>&1
  cmake --build build-$s -j 32 --target testing_dsyrk testing_zherk testing_dsyr2k testing_zher2k testing_dsymm testing_zhemm > build-$s.make.log 2>&1
  echo "$s built"
done
