#!/bin/bash
# usage: build.sh <name> <src dir> <cpu|cuda> [extra cmake args...]
# Release, d;z, static, MPI. External PaRSEC 301bae279 from parsec-inst-<cpu|cuda>,
# except name=base: internal PaRSEC of the source tree (master's pin 98debcdef).
T=/home/qcao3/dplasma/build-pr178; n=$1; src=$2; v=$3; shift 3
[ "$v" = cuda ] && CUDA=ON || CUDA=OFF
if [ "$n" = base ]; then P="-DDPLASMA_FORCE_INTERNAL_PARSEC=ON -DPARSEC_GPU_WITH_CUDA=$CUDA -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF"
else P="-DPaRSEC_ROOT=$T/parsec-inst-$v"; fi
mkdir -p $T/b-$n && cd $T/b-$n
{ echo "src $(git -C $src rev-parse HEAD)"; echo "src-diff $(git -C $src diff --stat HEAD 2>/dev/null | tail -1)"; echo "args $v $*"; echo "host $(hostname) $(date -u +%FT%TZ)"; } > $T/logs/build-$n.rev
cmake -G Ninja $src -DCMAKE_BUILD_TYPE=Release "-DDPLASMA_PRECISIONS=d;z" -DBUILD_SHARED_LIBS=OFF $P \
  -DDPLASMA_GPU_WITH_CUDA=$CUDA -DDPLASMA_GPU_WITH_HIP=OFF "-DCMAKE_CUDA_ARCHITECTURES=70;80" \
  "-DMPIEXEC_PREFLAGS=--bind-to;none;--oversubscribe" "$@" > $T/logs/configure-$n.log 2>&1 || { echo "configure $n FAILED"; tail -20 $T/logs/configure-$n.log; exit 1; }
nice -n 5 ninja -j 16 > $T/logs/build-$n.log 2>&1 || { echo "build $n FAILED"; grep -m5 -B2 -A12 "error" $T/logs/build-$n.log; exit 1; }
echo "build $n OK $(date -u +%T): $(ls tests/testing_* | wc -l) testing binaries" | tee -a $T/logs/build-$n.rev
