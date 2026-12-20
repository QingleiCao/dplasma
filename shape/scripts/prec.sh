#!/bin/bash
#SBATCH -p shared -w serotonin -N1 -n1 -c 14 --mem=40G -t 02:00:00 -J shape-prec
#SBATCH -o /home/qcao3/dplasma/build-jdf-shape/logs/prec-%j.out
# All four precisions: Release build of the converted tree (the baseline build is build-parsec-bump/cuda-after-sdcz, reused),
# then the non-GPU DPLASMA tests of both.
source /home/qcao3/dplasma/build-jdf-shape/common.sh
L=$T/logs/prec; mkdir -p $L; S=$L/summary.txt
echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) cores $(ncores)" >> $S
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe PARSEC_MCA_device_cuda_enabled=0
v=after; B=$T/cuda-$v-sdcz; mkdir -p $B && cd $B
{ echo "src $(git -C $T/src-$v rev-parse HEAD)"; echo "src-diff $(git -C $T/src-$v diff --stat HEAD -- . ':!parsec' | tail -1)"; echo "parsec $(git -C $T/src-$v/parsec rev-parse HEAD)"; echo "type Release sdcz host $(hostname) $(date -u +%FT%TZ)"; } > $T/logs/build-cuda-$v-sdcz.rev
cmake -G Ninja $T/src-$v -DCMAKE_BUILD_TYPE=Release "-DDPLASMA_PRECISIONS=s;d;c;z" -DBUILD_SHARED_LIBS=OFF \
  -DDPLASMA_FORCE_INTERNAL_PARSEC=ON -DDPLASMA_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_CUDA=ON \
  -DDPLASMA_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
  "-DCMAKE_CUDA_ARCHITECTURES=70;80;90" "-DMPIEXEC_PREFLAGS=--bind-to;none;--oversubscribe" > $T/logs/configure-cuda-$v-sdcz.log 2>&1 \
&& ninja -j 14 > $T/logs/build-cuda-$v-sdcz.log 2>&1; rc=$?
echo "build sdcz $v rc=$rc: $(ls tests/testing_* 2>/dev/null | grep -vc '\.c$') testing binaries, compiler warnings $(grep -c 'warning:' $T/logs/build-cuda-$v-sdcz.log), deprecation notes $(grep -c 'is deprecated' $T/logs/build-cuda-$v-sdcz.log) | $(date -u +%T)" >> $S
for v in after before; do cd $T/cuda-$v-sdcz || continue; [ -x tests/testing_zpotrf ] || continue
  flock .ctest.lock timeout -k 30 7200 ctest -L dplasma -LE gpu --timeout 600 --output-on-failure > $L/ctest-cpu-$v.log 2>&1
  echo "ctest sdcz cpu $v rc=$? | $(grep -oE '[0-9]+% tests passed.*' $L/ctest-cpu-$v.log) | $(grep -oE 'Total Test time.*' $L/ctest-cpu-$v.log) | $(date -u +%T)" >> $S
  cp Testing/Temporary/LastTest.log $L/ctest-cpu-$v.LastTest.log
done
echo "# end $(date -u +%FT%TZ)" >> $S
