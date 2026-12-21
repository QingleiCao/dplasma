#!/bin/bash
# usage: build.sh <dtd|poll|reg> [build-type=Release] [ninja target]
# dtd = branch dtd-testers-register-memory (master 6ed3519e + fix) with PaRSEC 301bae27; poll, reg = DPLASMA cde754a7 with the PaRSEC branches device-event-query-backoff and memory-registration-count (on 505a6312).
# s;d precisions, CUDA 70;80;90 (V100, A100, H100), static, internal PaRSEC through the parsec symlink.
T=/home/qcao3/dplasma/build-fix; v=$1; bt=${2:-Release}; B=$T/cuda-$v; [ $bt = Release ] || B=$T/cuda-$v-$(echo $bt | tr A-Z a-z)
n=$(basename $B)
mkdir -p $B && cd $B
{ echo "src $(git -C $T/src-$v rev-parse HEAD)"; echo "src-diff $(git -C $T/src-$v diff --stat HEAD -- . ':!parsec' | tail -1)"; echo "parsec $(git -C $T/src-$v/parsec rev-parse HEAD)"; echo "parsec-diff $(git -C $T/src-$v/parsec diff --stat HEAD | tail -1)"; echo "type $bt host $(hostname) $(date -u +%FT%TZ)"; } > $T/logs/build-$n.rev
if [ ! -f build.ninja ]; then
  cmake -G Ninja $T/src-$v -DCMAKE_BUILD_TYPE=$bt "-DDPLASMA_PRECISIONS=s;d" -DBUILD_SHARED_LIBS=OFF \
    -DDPLASMA_FORCE_INTERNAL_PARSEC=ON -DDPLASMA_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_CUDA=ON \
    -DDPLASMA_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
    "-DCMAKE_CUDA_ARCHITECTURES=70;80;90" "-DMPIEXEC_PREFLAGS=--bind-to;none;--oversubscribe" \
    > $T/logs/configure-$n.log 2>&1 || { echo "configure $n FAILED"; tail -20 $T/logs/configure-$n.log; exit 1; }
fi
nice -n 5 ninja -j 24 $3 > $T/logs/build-$n.log 2>&1 || { echo "build $n FAILED"; grep -m5 -B2 -A12 -E 'error|FAILED' $T/logs/build-$n.log | head -80; exit 1; }
echo "build $n OK at $(date -u +%T): $(ls tests/testing_* | wc -l) testing binaries, warnings: $(grep -c 'warning' $T/logs/build-$n.log)" | tee -a $T/logs/build-$n.rev
