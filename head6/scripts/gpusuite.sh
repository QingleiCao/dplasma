#!/bin/bash
# gpusuite.sh <one|two>: GPU tests of both builds. one: DPLASMA's one-GPU tests; two: DPLASMA's two-GPU tests and PaRSEC's own. Full output (-V) is kept: the residuals are compared.
TAG=gpusuite-$1; source /home/qcao3/review-pr191.Ug8qSY/r6/common.sh; start; one_node; nvidia-smi --query-gpu=index,name --format=csv,noheader >> $S; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $S
case $1 in one) sel=(-R "^dplasma.*(1gpu|gpuprobe)");; two) sel=(-R "cuda|gpu" -E "^dplasma.*(1gpu|gpuprobe)|blas_threadsafety");; parsec) sel=(-R "cuda|gpu" -E "^dplasma");; esac
for v in ${2:-base head}; do cd $R/b-$v-Release; ctest -V "${sel[@]}" --timeout 200 > $O/ctest-$v.log 2>&1; echo "gpu suite $1 $v rc=$? | $(grep 'tests passed' $O/ctest-$v.log) | $(grep 'Total Test' $O/ctest-$v.log)" >> $S; sed -n '/The following tests/,$p' $O/ctest-$v.log >> $S; done; fin
