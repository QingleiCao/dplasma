#!/bin/bash
source /home/qcao3/review-pr191.Ug8qSY/env.sh; v=$1; bt=$2; prec=$3; J=$4; B=$R/b-$v-$bt; mkdir -p $B; cd $B
[ -f build.ninja ] || cmake -G Ninja $R/src-$v -DCMAKE_BUILD_TYPE=$bt "-DDPLASMA_PRECISIONS=$prec" -DBUILD_SHARED_LIBS=OFF -DDPLASMA_FORCE_INTERNAL_PARSEC=ON \
   -DDPLASMA_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_CUDA=ON -DDPLASMA_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
   "-DCMAKE_CUDA_ARCHITECTURES=70;80" "-DMPIEXEC_PREFLAGS=--bind-to;none;--oversubscribe" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON > $R/logs/conf-$v-$bt.log 2>&1
ninja -k 0 -j $J >> $R/logs/build-$v-$bt.log 2>&1; rc=$?
echo "build $v $bt host=$(hostname) gcc=$(gcc -dumpfullversion) rc=$rc testers=$(ls tests/testing_* 2>/dev/null | grep -vc '\.c$') implicit=$(grep -c 'implicit declaration' $R/logs/build-$v-$bt.log) deprecated=$(grep -c 'is deprecated' $R/logs/build-$v-$bt.log) $(date -u +%T)" >> $S; exit $rc
