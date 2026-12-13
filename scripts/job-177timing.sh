#!/bin/bash
#SBATCH -J pr177-timing-895
#SBATCH -p shared
#SBATCH --gres=gpu:2
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH -t 01:00:00
#SBATCH -o /home/qcao3/dplasma/build-pr175/results/job-%j.out
# ICLDisco/dplasma#177, follow-up to job 77156: resolve the 1-3% time difference that 7 runs could not.
# Same builds, configurations and launch as job-177merge.sh step 3, with 21 runs per variant and
# configuration in ABBA order (the variant that runs first alternates), plus 3 more statistics runs each
# to see the run-to-run spread of the GPU traffic. Then the 11-shape sweep and ctest -L gpu with assertions
# on two GPUs per process, against PaRSEC #895 (job 77156 ran them against 98debcdef, whose OWNED assertion
# aborts every low-memory run).
#   177merge-895-dbg = 177merge with PaRSEC 9ae52c665 (#895), d, -O2 -g with assertions, PARSEC_DEBUG_PARANOID
#   177prevmerge = 9debf96a merged into master 025f3a36 (tree 87c9fa5a), d, RelWithDebInfo
#   177merge     = 0747e007 merged into master 025f3a36 (tree 210628c6), RelWithDebInfo
T=/home/qcao3/dplasma/build-pr175
R=$T/results/177timing-$SLURM_JOB_ID; mkdir -p $R
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
MPIEXEC=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/openmpi-5.0.5-24tp3ez2epnadfl3x57bpvg5epgjshqh/bin/mpiexec
ulimit -c 0
echo "node $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; nvidia-smi -L
BEFORE=177prevmerge; AFTER=177merge
run() {  # <variant> <tag> <np> <blocks> <tester args...>
  local v=$1 tag=$2 np=$3 blocks=$4; shift 4
  local L=$R/$v-$tag.log
  (cd $T/cuda-$v/tests && timeout -s KILL 600 $MPIEXEC -n $np --bind-to none ${PARSEC_MCA_device_show_statistics:+-x PARSEC_MCA_device_show_statistics} ./testing_dgemm -t 320 -g 2 "$@" \
     -- --mca device_cuda_memory_number_of_blocks $blocks > $L 2>&1); echo "rc=$?" >> $L
}
for i in $(seq 1 21); do
  if [ $((i % 2)) = 1 ]; then order="$BEFORE $AFTER"; else order="$AFTER $BEFORE"; fi
  for v in $order; do
    run $v A-t$i 1 201 -M 6400 -N 320 -K 12800 -P 1
    run $v B-t$i 4 41  -M 3200 -N 960 -K 12800 -P 2
  done
done
grep -H "gflops" $R/*-t[0-9]*.log | grep '\[\*\*\*\*\]' | sed 's#.*/##' > $R/timing.txt; wc -l $R/timing.txt
for s in 2 3 4; do
  for v in $BEFORE $AFTER; do
    PARSEC_MCA_device_show_statistics=1 run $v A-stats$s 1 201 -M 6400 -N 320 -K 12800 -P 1
    PARSEC_MCA_device_show_statistics=1 run $v B-stats$s 4 41  -M 3200 -N 960 -K 12800 -P 2
  done
done
sw() {  # <variant> <tag> <np> <args...>  (as in job-177merge.sh)
  local v=$1 tag=$2 np=$3; shift 3
  local L=$R/sweep-$v-$tag.log
  (cd $T/cuda-$v/tests && timeout -s KILL 300 $MPIEXEC -n $np --bind-to none ./testing_dgemm -t 320 -x -v=5 -g 2 "$@" -- --mca device_cuda_memory_number_of_blocks 21 > $L 2>&1); local rc=$?
  printf '%-16s %-22s rc=%-3s PASSED=%s FAILED=%s %s\n' $v $tag $rc $(grep -c 'PASSED' $L) $(grep -c 'FAILED !' $L) \
    "$(grep -m1 -oE 'Assertion .*failed|Caught signal [0-9]+ \([A-Za-z ]+\)|Floating point exception|SIGFPE' $L)"
}
v=177merge-895-dbg
for N in 960 1300 1620 1940 2260 2580 3200; do sw $v np4-P2-N$N 4 -N $N -P 2; done
sw $v np2-P2-N1940 2 -N 1940 -P 2
sw $v np2-P1-N1940 2 -N 1940 -P 1
sw $v np4-P2-M960-N19200 4 -M 960 -N 19200 -K 960 -P 2
sw $v np4-P2-M19200-N960 4 -M 19200 -N 960 -K 960 -P 2
(cd $T/cuda-$v && ctest -L gpu --timeout 600 --output-on-failure > $R/ctest-gpu-$v.log 2>&1)
grep -E "tests passed|tests failed|\(Failed\)|\(Timeout\)" $R/ctest-gpu-$v.log
echo "=== $(date +%T) done"
