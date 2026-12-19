#!/bin/bash
# usage: build_parsec.sh <cpu|cuda>   -> installs PaRSEC 301bae279 (the pin of PR #178) into parsec-inst-<v>
T=/home/qcao3/dplasma/build-pr178; v=$1
[ "$v" = cuda ] && CUDA=ON || CUDA=OFF
mkdir -p $T/b-parsec-$v && cd $T/b-parsec-$v
cmake -G Ninja $T/parsec-301bae279 -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_PREFIX=$T/parsec-inst-$v \
  -DPARSEC_GPU_WITH_CUDA=$CUDA -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF -DBUILD_TESTING=OFF \
  "-DCMAKE_CUDA_ARCHITECTURES=70;80" > $T/logs/configure-parsec-$v.log 2>&1 || { echo "configure parsec-$v FAILED"; tail -20 $T/logs/configure-parsec-$v.log; exit 1; }
nice -n 5 ninja -j 16 install > $T/logs/build-parsec-$v.log 2>&1 || { echo "build parsec-$v FAILED"; tail -30 $T/logs/build-parsec-$v.log; exit 1; }
echo "parsec-$v OK $(date -u +%T) $(git -C $T/parsec-301bae279 rev-parse --short HEAD)"
