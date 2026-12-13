#!/bin/bash
#SBATCH -J pr177-c
#SBATCH -p shared
#SBATCH -w guyot
#SBATCH --gres=gpu:2
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH -t 00:45:00
#SBATCH -o /home/qcao3/dplasma/build-pr175/results/job-%j.out
# ICLDisco/dplasma#177, follow-up to job 77385, two questions:
# 1. Is configuration B slower with d = 1 (PR head) than with d = 3 (9debf96a)? Job 77385 says +9 % median
#    (Mann-Whitney p = 0.03, paired p = 0.30) with a large spread; its runs are one GEMM per process, and its
#    four ranks of B share cores (PaRSEC warns of it). Here each process runs the GEMM 11 times (--nruns;
#    the tester frees GPU memory before each run, run 1 is dropped as warm-up), in two layouts:
#      orig  = the launch of jobs 77156/77385 (mpiexec --bind-to none), confined to 4 cores (8 hardware
#              threads) with taskset, as the 8-CPU allocation of those jobs was;
#      bound = each rank on 4 cores of its own (mpiexec --map-by slot:PE=4 --bind-to core).
#    6 launches per variant, configuration and layout, ABBA order.
# 2. Is the UNDER_TRANSFER assertion that aborted the N=2580 sweep run of job 77385 (177merge-895-dbg)
#    reproducible, and does master with the same PaRSEC hit it? 10 runs of that shape on each, alternating,
#    same launch as the sweep, confined like "orig".
#   177prevmerge      = 9debf96a merged into master 025f3a36 (tree 87c9fa5a), d, RelWithDebInfo
#   177merge          = 0747e007 merged into master 025f3a36 (tree 210628c6), RelWithDebInfo
#   177merge-895-dbg  = 177merge with PaRSEC 9ae52c665 (#895), d, -O2 -g with assertions, PARSEC_DEBUG_PARANOID
#   mastercur-895-dbg = master 025f3a36 with PaRSEC 9ae52c665 (#895), same flags (build3.sh ... dbg)
T=/home/qcao3/dplasma/build-pr175
R=$T/results/177c-$SLURM_JOB_ID; mkdir -p $R
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
MPIEXEC=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/openmpi-5.0.5-24tp3ez2epnadfl3x57bpvg5epgjshqh/bin/mpiexec
ulimit -c 0
# 4 cores of the allocation with their hardware-thread siblings
ORIG8=$(python3 -c '
import os
aff = sorted(os.sched_getaffinity(0)); out = []
for c in aff:
    if c in out or len(out) >= 8: continue
    s = open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().strip()
    sib = []
    for part in s.split(","):
        a, _, b = part.partition("-"); sib += range(int(a), int(b or a) + 1)
    out += [x for x in sib if x in aff and x not in out]
print(",".join(map(str, out[:8])))')
echo "node $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, allocation $(taskset -cp $$ | sed 's/.*: //'), orig CPUs $ORIG8"
nvidia-smi -L
BEFORE=177prevmerge; AFTER=177merge
run() {  # <variant> <layout> <tag> <np> <blocks> <tester args...>
  local v=$1 lay=$2 tag=$3 np=$4 blocks=$5; shift 5
  local L=$R/$v-$lay-$tag.log
  if [ $lay = orig ]; then pre=(taskset -c $ORIG8 $MPIEXEC -n $np --bind-to none)
  else pre=($MPIEXEC -n $np --map-by slot:PE=4 --bind-to core); fi
  (cd $T/cuda-$v/tests && timeout -s KILL 600 "${pre[@]}" ./testing_dgemm -t 320 -g 2 --nruns 11 "$@" \
     -- --mca device_cuda_memory_number_of_blocks $blocks > $L 2>&1); echo "rc=$?" >> $L
}
for i in $(seq 1 6); do
  if [ $((i % 2)) = 1 ]; then order="$BEFORE $AFTER"; else order="$AFTER $BEFORE"; fi
  for v in $order; do
    for lay in orig bound; do
      run $v $lay A-n$i 1 201 -M 6400 -N 320 -K 12800 -P 1
      run $v $lay B-n$i 4 41  -M 3200 -N 960 -K 12800 -P 2
    done
  done
done
grep -c '\[\*\*\*\*\] TIME' $R/*-n[0-9]*.log | sed 's#.*/##' > $R/nruns-count.txt; cat $R/nruns-count.txt | awk -F: '$2!=11' | head
sw() {  # <variant> <tag> <np> <args...>  (the sweep launch of job-177timing.sh)
  local v=$1 tag=$2 np=$3; shift 3
  local L=$R/sweep-$v-$tag.log
  (cd $T/cuda-$v/tests && timeout -s KILL 180 taskset -c $ORIG8 $MPIEXEC -n $np --bind-to none ./testing_dgemm -t 320 -x -v=5 -g 2 "$@" -- --mca device_cuda_memory_number_of_blocks 21 > $L 2>&1); local rc=$?
  printf '%-18s %-22s rc=%-3s PASSED=%s FAILED=%s %s\n' $v $tag $rc $(grep -c 'PASSED' $L) $(grep -c 'FAILED !' $L) \
    "$(grep -m1 -oE 'Assertion .*failed|Caught signal [0-9]+ \([A-Za-z ]+\)|Floating point exception|SIGFPE' $L)"
}
for i in $(seq 1 10); do
  for v in 177merge-895-dbg mastercur-895-dbg; do sw $v np4-P2-N2580-r$i 4 -N 2580 -P 2; done
done
echo "=== $(date +%T) done"
