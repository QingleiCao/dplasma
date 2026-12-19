#!/bin/bash
# Debug (assertions on) PaRSEC 301bae279 + DPLASMA at src-min, CPU only, d;z, static -> b-min-dbg
T=/home/qcao3/dplasma/build-pr178
mkdir -p $T/b-min-dbg && cd $T/b-min-dbg
{ echo "src $(git -C $T/src-min rev-parse HEAD)"; echo "src-diff $(git -C $T/src-min diff --stat HEAD | tail -1)"; echo "host $(hostname) $(date -u +%FT%TZ)"; } > $T/logs/build-min-dbg.rev
cmake -G Ninja $T/src-min -DCMAKE_BUILD_TYPE=Debug "-DDPLASMA_PRECISIONS=d;z" -DBUILD_SHARED_LIBS=OFF -DPaRSEC_ROOT=$T/parsec-inst-cpu-dbg \
  -DDPLASMA_GPU_WITH_CUDA=OFF -DDPLASMA_GPU_WITH_HIP=OFF "-DMPIEXEC_PREFLAGS=--bind-to;none;--oversubscribe" > $T/logs/configure-min-dbg.log 2>&1 || { echo "configure min-dbg FAILED"; exit 1; }
nice -n 5 ninja -j 24 > $T/logs/build-min-dbg.log 2>&1 || { echo "build min-dbg FAILED"; grep -m5 -B2 -A12 "error" $T/logs/build-min-dbg.log; exit 1; }
echo "build min-dbg OK $(date -u +%T)" | tee -a $T/logs/build-min-dbg.rev
