#!/bin/bash
#SBATCH -J pr177-merge
#SBATCH -p shared
#SBATCH --gres=gpu:2
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH -t 02:00:00
#SBATCH -o /home/qcao3/dplasma/build-pr175/results/job-%j.out
# ICLDisco/dplasma#177 review round, two GPUs per process, on the trees CI tests: the PR merged into
# master 025f3a36, with master's PaRSEC 98debcdef.
#   177prevmerge = 9debf96a (PR before the review) merged into master (tree 87c9fa5a), d
#   177merge     = 0747e007 (PR after the review)  merged into master (tree 210628c6), s;d;c;z
#   177merge-dbg = 177merge, d, with assertions and PARSEC_DEBUG_PARANOID
#   mastercur    = master 025f3a36, d
# All RelWithDebInfo (-O2 -g -DNDEBUG) unless -dbg.
T=/home/qcao3/dplasma/build-pr175
R=$T/results/177merge-$SLURM_JOB_ID; mkdir -p $R
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
MPIEXEC=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/openmpi-5.0.5-24tp3ez2epnadfl3x57bpvg5epgjshqh/bin/mpiexec
ulimit -c 0
echo "node $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; nvidia-smi -L
BEFORE=177prevmerge; AFTER=177merge
# Configurations where counting one C column per GPU changes d (A: 1 process, B: 4 ranks 2x2).
run() {  # <variant> <tag> <np> <blocks> <tester args...>
  local v=$1 tag=$2 np=$3 blocks=$4; shift 4
  local L=$R/$v-$tag.log
  (cd $T/cuda-$v/tests && timeout -s KILL 600 $MPIEXEC -n $np --bind-to none ${PARSEC_MCA_device_show_statistics:+-x PARSEC_MCA_device_show_statistics} ./testing_dgemm -t 320 -g 2 "$@" \
     -- --mca device_cuda_memory_number_of_blocks $blocks > $L 2>&1); echo "rc=$?" >> $L
}
# 1. b, c, d as the binaries compute them (args of parsec_dgemm_NN_gpu_new at its breakpoint; gdb then kills the run)
for v in $BEFORE $AFTER; do
  for cfg in A B; do
    if [ $cfg = A ]; then np=1; args="-M 6400 -N 320 -K 12800 -P 1"; blocks=201; else np=4; args="-M 3200 -N 960 -K 12800 -P 2"; blocks=41; fi
    (cd $T/cuda-$v/tests && timeout -s KILL 300 $MPIEXEC -n $np --bind-to none gdb -q -batch -nx \
       -ex 'set breakpoint pending on' -ex 'break parsec_dgemm_NN_gpu_new' -ex run \
       --args ./testing_dgemm -t 320 -g 2 $args -- --mca device_cuda_memory_number_of_blocks $blocks > $R/gdb-$v-$cfg.log 2>&1)
    echo "$v $cfg: $(grep -m1 -oE 'tB=[^,]*, tC=[^,]*, tD=[^,]*, tP=[^,]*, tQ=[^,]*, LOOK_AHEAD=[^,]*, nb_gpu_devices=[^,]*' $R/gdb-$v-$cfg.log)"
  done
done
# 2. correctness (-x) and GPU traffic (device_show_statistics) per config
for v in $BEFORE $AFTER; do
  run $v A-check 1 201 -M 6400 -N 320 -K 12800 -P 1 -x -v=5
  run $v B-check 4 41  -M 3200 -N 960 -K 12800 -P 2 -x -v=5
  PARSEC_MCA_device_show_statistics=1 run $v A-stats 1 201 -M 6400 -N 320 -K 12800 -P 1
  PARSEC_MCA_device_show_statistics=1 run $v B-stats 4 41  -M 3200 -N 960 -K 12800 -P 2
  for t in A-check B-check; do echo "$v $t: PASSED=$(grep -c PASSED $R/$v-$t.log) FAILED=$(grep -c 'FAILED' $R/$v-$t.log) $(tail -1 $R/$v-$t.log)"; done
done
# 3. timing, 7 alternating runs per variant and config
for i in 1 2 3 4 5 6 7; do
  for v in $BEFORE $AFTER; do
    run $v A-t$i 1 201 -M 6400 -N 320 -K 12800 -P 1
    run $v B-t$i 4 41  -M 3200 -N 960 -K 12800 -P 2
  done
done
grep -H "gflops" $R/*-t[0-9].log | sed 's#.*/##' > $R/timing.txt; wc -l $R/timing.txt
# 3b. the shape sweep of the first round, 21 blocks per GPU, -x; master shows the crash on the thin shapes
sw() {  # <variant> <tag> <np> <args...>
  local v=$1 tag=$2 np=$3; shift 3
  local L=$R/sweep-$v-$tag.log
  (cd $T/cuda-$v/tests && timeout -s KILL 300 $MPIEXEC -n $np --bind-to none ./testing_dgemm -t 320 -x -v=5 -g 2 "$@" -- --mca device_cuda_memory_number_of_blocks 21 > $L 2>&1); local rc=$?
  printf '%-12s %-22s rc=%-3s PASSED=%s FAILED=%s %s\n' $v $tag $rc $(grep -c 'PASSED' $L) $(grep -c 'FAILED !' $L) \
    "$(grep -m1 -oE 'Assertion .*failed|Caught signal [0-9]+ \([A-Za-z ]+\)|Floating point exception|SIGFPE' $L)"
}
for v in 177merge-dbg $AFTER mastercur; do
  if [ $v != mastercur ]; then
    for N in 960 1300 1620 1940 2260 2580 3200; do sw $v np4-P2-N$N 4 -N $N -P 2; done
    sw $v np2-P2-N1940 2 -N 1940 -P 2
    sw $v np2-P1-N1940 2 -N 1940 -P 1
  fi
  sw $v np4-P2-M960-N19200 4 -M 960 -N 19200 -K 960 -P 2
  sw $v np4-P2-M19200-N960 4 -M 19200 -N 960 -K 960 -P 2
done
# 4. the GPU ctest suite on two GPUs, lowmem included (assertion build d; release-like s;d;c;z)
(cd $T/cuda-177merge-dbg && ctest -L gpu --timeout 600 --output-on-failure > $R/ctest-gpu-177merge-dbg.log 2>&1)
grep -E "tests passed|tests failed|\(Failed\)|\(Timeout\)" $R/ctest-gpu-177merge-dbg.log
(cd $T/cuda-177merge && ctest -L gpu --timeout 600 --output-on-failure > $R/ctest-gpu-177merge.log 2>&1)
grep -E "tests passed|tests failed|\(Failed\)|\(Timeout\)" $R/ctest-gpu-177merge.log
echo "=== $(date +%T) done"
