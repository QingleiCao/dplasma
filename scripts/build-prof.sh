#!/bin/bash
set -e
cd "${BENCH_DIR:?set BENCH_DIR to the benchmark directory}"
for s in base pr; do
  cmake -S src-$s -B prof-$s -DCMAKE_BUILD_TYPE=Release -DDPLASMA_PRECISIONS="d;z" \
    -DPARSEC_GPU_WITH_CUDA=OFF -DDPLASMA_GPU_WITH_CUDA=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
    -DPARSEC_PROF_TRACE=ON > prof-$s.cmake.log 2>&1
  cmake --build prof-$s -j 24 --target testing_dsyrk testing_dsyr2k testing_dsymm > prof-$s.make.log 2>&1
  echo "prof-$s built"
done
cmake -S parsec-up -B ptt-tools -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DPARSEC_PROF_TRACE=ON \
  -DPARSEC_DIST_WITH_MPI=OFF -DPARSEC_GPU_WITH_CUDA=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
  -DPython_EXECUTABLE="${PTT_PYTHON:?python with pandas+cython}" > ptt.cmake.log 2>&1
cmake --build ptt-tools -j 24 --target pbt2ptt > ptt.make.log 2>&1
echo "ptt built"
