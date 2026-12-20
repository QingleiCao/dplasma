#!/bin/bash
#SBATCH -p shared -w serotonin -N1 -n1 -c 14 --mem=40G -t 01:30:00 -J shape-cov
#SBATCH -o /home/qcao3/dplasma/build-jdf-shape/logs/cov-%j.out
# Which receives do the tests exercise, and with how many bytes? Build src-cov (branch jdf-shape plus a scratch logging macro around
# parsec_dep_wire_receive in dplasmajdf.h) and run the DPLASMA tests; every receive that a shape sizes appends one line to a file of its process.
# usage: sbatch cov.sh                       CPU build (precision d), the non-GPU suite and the extra four-rank runs of cov-extra.txt
#        sbatch -w methane --gres=gpu:nvidia:1 -c 16 --mem=48G cov.sh gpu     CUDA build, the GPU suite
source /home/qcao3/dplasma/build-jdf-shape/common.sh
MODE=${1:-cpu}; L=$T/logs/cov-$MODE; mkdir -p $L; S=$L/summary.txt; B=$T/$MODE-cov; [ $MODE = gpu ] && CUDA=ON || CUDA=OFF
echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) cores $(ncores) mode $MODE CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $S
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
mkdir -p $B && cd $B
{ echo "src $(git -C $T/src-cov rev-parse HEAD)"; echo "src-diff $(git -C $T/src-cov diff --stat HEAD -- . ':!parsec' | tail -1)"; echo "parsec $(git -C $T/src-cov/parsec rev-parse HEAD)"; } > $T/logs/build-$MODE-cov.rev
cmake -G Ninja $T/src-cov -DCMAKE_BUILD_TYPE=Release "-DDPLASMA_PRECISIONS=d" -DBUILD_SHARED_LIBS=OFF -DDPLASMA_FORCE_INTERNAL_PARSEC=ON \
  -DDPLASMA_GPU_WITH_CUDA=$CUDA -DPARSEC_GPU_WITH_CUDA=$CUDA -DDPLASMA_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
  "-DCMAKE_CUDA_ARCHITECTURES=70;80;90" "-DMPIEXEC_PREFLAGS=--bind-to;none;--oversubscribe" > $T/logs/configure-$MODE-cov.log 2>&1 && ninja -j $(ncores) > $T/logs/build-$MODE-cov.log 2>&1; rc=$?
echo "build $MODE-cov rc=$rc: $(ls tests/testing_* 2>/dev/null | grep -vc '\.c$') testing binaries | $(date -u +%T)" >> $S
[ $rc -eq 0 ] || exit 1
collect() { cat $1/r.* 2>/dev/null | sort | uniq -c > $2; echo "$3: $(cat $1/r.* 2>/dev/null | wc -l) receives in $(ls $1 | wc -l) processes, $(wc -l < $2) distinct lines" >> $S; rm -rf $1; }
export SHAPE_COV_DIR=$L/recv; rm -rf $SHAPE_COV_DIR; mkdir -p $SHAPE_COV_DIR
if [ $MODE = gpu ]; then
  # one process first (a receive there can only come from the GPU code that makes a host copy, or from a reshape), then every GPU test
  timeout -k 30 3600 ctest -L dplasma -R "cuda|gpu" -E "_mpi" --timeout 600 --output-on-failure > $L/ctest-shm.log 2>&1
  echo "ctest gpu, one process rc=$? | $(grep -oE '[0-9]+% tests passed.*' $L/ctest-shm.log) | $(date -u +%T)" >> $S
  collect $SHAPE_COV_DIR $L/recv-gpu-shm.txt "gpu suite, one process"; mkdir -p $SHAPE_COV_DIR
  timeout -k 30 3600 ctest -L dplasma -R "cuda|gpu" --timeout 600 --output-on-failure > $L/ctest.log 2>&1
  echo "ctest gpu rc=$? | $(grep -oE '[0-9]+% tests passed.*' $L/ctest.log) | $(date -u +%T)" >> $S
  collect $SHAPE_COV_DIR $L/recv-ctest.txt "gpu suite"
else
  export PARSEC_MCA_device_cuda_enabled=0
  timeout -k 30 3600 ctest -L dplasma --timeout 600 --output-on-failure > $L/ctest.log 2>&1
  echo "ctest rc=$? | $(grep -oE '[0-9]+% tests passed.*' $L/ctest.log) | $(grep -oE 'Total Test time.*' $L/ctest.log) | $(date -u +%T)" >> $S
  collect $SHAPE_COV_DIR $L/recv-ctest.txt "non-GPU suite"
  # extra four-rank runs of testers the suite does not run on several ranks, or runs on one process grid only: one command per line
  # of cov-extra.txt (@B@ = build directory), on the instrumented build and on the two builds under comparison
  for b in cpu-cov cuda-before cuda-after; do : > $L/extra-$b.log; mkdir -p $SHAPE_COV_DIR
    while IFS= read -r cmd <&3; do [ -n "$cmd" ] || continue; echo "### $cmd" >> $L/extra-$b.log
      ( cd $T/$b/tests && timeout -s KILL 300 bash -c "${cmd//@B@/$T/$b}" >> $L/extra-$b.log 2>&1 < /dev/null ); echo "### rc=$?" >> $L/extra-$b.log; done 3< $T/cov-extra.txt
    echo "extra runs on $b: $(grep -a -o '### rc=[0-9]*' $L/extra-$b.log | wc -l), failed $(grep -a -o '### rc=[0-9]*' $L/extra-$b.log | grep -vc 'rc=0$')" >> $S
    if [ $b = cpu-cov ]; then collect $SHAPE_COV_DIR $L/recv-extra.txt "extra runs"; else rm -rf $SHAPE_COV_DIR; fi
  done
fi
echo "# end $(date -u +%FT%TZ)" >> $S
