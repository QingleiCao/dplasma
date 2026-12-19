#!/bin/bash
# Debug (assertions on) PaRSEC 301bae279 + DPLASMA at src-fix, CPU only, d;z, static -> b-fix-dbg
T=/home/qcao3/dplasma/build-pr178
mkdir -p $T/b-parsec-cpu-dbg && cd $T/b-parsec-cpu-dbg
cmake -G Ninja $T/parsec-301bae279 -DCMAKE_BUILD_TYPE=Debug -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_PREFIX=$T/parsec-inst-cpu-dbg \
  -DPARSEC_GPU_WITH_CUDA=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF -DBUILD_TESTING=OFF > $T/logs/configure-parsec-cpu-dbg.log 2>&1 || { echo "configure parsec dbg FAILED"; exit 1; }
nice -n 5 ninja -j 16 install > $T/logs/build-parsec-cpu-dbg.log 2>&1 || { echo "build parsec dbg FAILED"; exit 1; }
mkdir -p $T/b-fix-dbg && cd $T/b-fix-dbg
{ echo "src $(git -C $T/src-fix rev-parse HEAD)"; echo "src-diff $(git -C $T/src-fix diff --stat HEAD | tail -1)"; echo "host $(hostname) $(date -u +%FT%TZ)"; } > $T/logs/build-fix-dbg.rev
cmake -G Ninja $T/src-fix -DCMAKE_BUILD_TYPE=Debug "-DDPLASMA_PRECISIONS=d;z" -DBUILD_SHARED_LIBS=OFF -DPaRSEC_ROOT=$T/parsec-inst-cpu-dbg \
  -DDPLASMA_GPU_WITH_CUDA=OFF -DDPLASMA_GPU_WITH_HIP=OFF "-DMPIEXEC_PREFLAGS=--bind-to;none;--oversubscribe" > $T/logs/configure-fix-dbg.log 2>&1 || { echo "configure fix-dbg FAILED"; exit 1; }
nice -n 5 ninja -j 24 > $T/logs/build-fix-dbg.log 2>&1 || { echo "build fix-dbg FAILED"; grep -m5 -B2 -A12 "error" $T/logs/build-fix-dbg.log; exit 1; }
echo "build fix-dbg OK $(date -u +%T)" | tee -a $T/logs/build-fix-dbg.rev
