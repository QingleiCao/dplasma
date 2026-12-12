#!/bin/bash
#SBATCH -J pr177-v2
#SBATCH -p shared
#SBATCH --gres=gpu:2
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH -t 02:30:00
#SBATCH -o /home/qcao3/dplasma/build-pr175/results/job-%j.out
# ICLDisco/dplasma#177 review round: two GPUs per process.
#   177prev = PR head before the review (9debf96a), 177v2 = after (89e14a78), both on PaRSEC 98debcdef,
#   RelWithDebInfo (-O2 -g -DNDEBUG); 177v2-895-dbg = 177v2 with assertions + PARSEC_DEBUG_PARANOID on PaRSEC 9ae52c665
#   (#895: with 98debcdef the assertion builds abort on PaRSEC's OWNED assertion under low memory).
T=/home/qcao3/dplasma/build-pr175
R=$T/results/177v2-$SLURM_JOB_ID; mkdir -p $R
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
MPIEXEC=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/openmpi-5.0.5-24tp3ez2epnadfl3x57bpvg5epgjshqh/bin/mpiexec
ulimit -c 0
echo "node $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; nvidia-smi -L
# Configurations where the C-column floor changes d (A: 1 process, B: 4 ranks 2x2).
run() {  # <variant> <tag> <np> <blocks> <extra mca...> -- <tester args...>
  local v=$1 tag=$2 np=$3 blocks=$4; shift 4
  local L=$R/$v-$tag.log
  (cd $T/cuda-$v/tests && timeout -s KILL 600 $MPIEXEC -n $np --bind-to none ${PARSEC_MCA_device_show_statistics:+-x PARSEC_MCA_device_show_statistics} ./testing_dgemm -t 320 -g 2 "$@" \
     -- --mca device_cuda_memory_number_of_blocks $blocks > $L 2>&1); echo "rc=$?" >> $L
}
# 1. b, c, d as the binaries compute them (args of parsec_dgemm_NN_gpu_new at its breakpoint; gdb then kills the run)
for v in 177prev 177v2; do
  for cfg in A B; do
    if [ $cfg = A ]; then np=1; args="-M 6400 -N 320 -K 12800 -P 1"; blocks=201; else np=4; args="-M 3200 -N 960 -K 12800 -P 2"; blocks=41; fi
    (cd $T/cuda-$v/tests && timeout -s KILL 300 $MPIEXEC -n $np --bind-to none gdb -q -batch -nx \
       -ex 'set breakpoint pending on' -ex 'break parsec_dgemm_NN_gpu_new' -ex run \
       --args ./testing_dgemm -t 320 -g 2 $args -- --mca device_cuda_memory_number_of_blocks $blocks > $R/gdb-$v-$cfg.log 2>&1)
    echo "$v $cfg: $(grep -m1 -oE 'tB=[^,]*, tC=[^,]*, tD=[^,]*, tP=[^,]*, tQ=[^,]*, LOOK_AHEAD=[^,]*, nb_gpu_devices=[^,]*' $R/gdb-$v-$cfg.log)"
  done
done
# 2. correctness (-x) and GPU traffic (device_show_statistics) per config
for v in 177prev 177v2; do
  run $v A-check 1 201 -M 6400 -N 320 -K 12800 -P 1 -x -v=5
  run $v B-check 4 41  -M 3200 -N 960 -K 12800 -P 2 -x -v=5
  PARSEC_MCA_device_show_statistics=1 run $v A-stats 1 201 -M 6400 -N 320 -K 12800 -P 1
  PARSEC_MCA_device_show_statistics=1 run $v B-stats 4 41  -M 3200 -N 960 -K 12800 -P 2
  for t in A-check B-check; do echo "$v $t: PASSED=$(grep -c PASSED $R/$v-$t.log) FAILED=$(grep -c 'FAILED' $R/$v-$t.log) $(tail -1 $R/$v-$t.log)"; done
done
# 3. timing, 7 alternating runs per variant and config
for i in 1 2 3 4 5 6 7; do
  for v in 177prev 177v2; do
    run $v A-t$i 1 201 -M 6400 -N 320 -K 12800 -P 1
    run $v B-t$i 4 41  -M 3200 -N 960 -K 12800 -P 2
  done
done
grep -H "gflops" $R/*-t[0-9].log | sed 's#.*/##' > $R/timing.txt; wc -l $R/timing.txt
# 3b. the shape sweep of the first round (job-gemmfix2.sh), on the updated branch, 21 blocks per GPU, -x
sw() {  # <variant> <tag> <np> <args...>
  local v=$1 tag=$2 np=$3; shift 3
  local L=$R/sweep-$v-$tag.log
  (cd $T/cuda-$v/tests && timeout -s KILL 300 $MPIEXEC -n $np --bind-to none ./testing_dgemm -t 320 -x -v=5 -g 2 "$@" -- --mca device_cuda_memory_number_of_blocks 21 > $L 2>&1); local rc=$?
  printf '%-10s %-22s rc=%-3s PASSED=%s FAILED=%s %s\n' $v $tag $rc $(grep -c 'PASSED' $L) $(grep -c 'FAILED !' $L) \
    "$(grep -m1 -oE 'Assertion .*failed|Caught signal [0-9]+ \([A-Za-z ]+\)|Floating point exception|SIGFPE' $L)"
}
for v in 177v2-895-dbg 177v2; do
  for N in 960 1300 1620 1940 2260 2580 3200; do sw $v np4-P2-N$N 4 -N $N -P 2; done
  sw $v np2-P2-N1940 2 -N 1940 -P 2
  sw $v np2-P1-N1940 2 -N 1940 -P 1
  sw $v np4-P2-M960-N19200 4 -M 960 -N 19200 -K 960 -P 2
  sw $v np4-P2-M19200-N960 4 -M 19200 -N 960 -K 960 -P 2
done
# 4. the GPU ctest suite on two GPUs (assertion build, then the CI-like run on all precisions)
(cd $T/cuda-177v2-895-dbg && ctest -L gpu --timeout 600 --output-on-failure > $R/ctest-gpu-177v2-895-dbg.log 2>&1)
grep -E "tests passed|tests failed|\(Failed\)|\(Timeout\)" $R/ctest-gpu-177v2-895-dbg.log
(cd $T/cuda-177v2 && ctest -L '^gpu$' --timeout 600 --output-on-failure > $R/ctest-gpu-177v2.log 2>&1)
grep -E "tests passed|tests failed|\(Failed\)|\(Timeout\)" $R/ctest-gpu-177v2.log
(cd $T/cuda-177mt && ctest -R 'dgemm_2gpu_cuda_(wide|tall)_mpi$' --timeout 600 --output-on-failure > $R/ctest-new-177mt.log 2>&1)
grep -E "tests passed|tests failed|\(Failed\)|\(Timeout\)|Exception" $R/ctest-new-177mt.log
(cd $T/cuda-177v2-895 && ctest -L '^gpu$' --timeout 600 --output-on-failure > $R/ctest-gpu-177v2-895.log 2>&1)
grep -E "tests passed|tests failed|\(Failed\)|\(Timeout\)" $R/ctest-gpu-177v2-895.log
echo "=== $(date +%T) done"
