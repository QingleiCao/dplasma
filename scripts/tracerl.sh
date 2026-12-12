#!/bin/bash
# PaRSEC traces of SYRK L on guyot (2 ranks over the HCA): PR (prof-lk) vs rank-local gate prototype (prof-rl), EXPERIMENT ONLY.
#SBATCH -p shared -w guyot -N 1 --ntasks=2 --ntasks-per-socket=1 --cpus-per-task=64 -t 01:00:00 -J pr10-rltrace -o tracerl-%j.out
ulimit -c 0
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
unset UCX_NET_DEVICES
B="${BENCH_DIR:?set BENCH_DIR}"; DST=$B/multinode/tracesib_rl
L="-np 2 --map-by ppr:1:package:PE=32 --bind-to core"; G="-P 1 -c 32"
IB="--mca pml ucx -x UCX_TLS=self,rc_x -x UCX_NET_DEVICES=mlx5_5:1"
A="-M 20000 -N 20000 -K 20000 -t 320 -u L"
T=/tmp/pr10-tracesrl-$SLURM_JOB_ID
for rep in 1 2 3; do mkdir -p $T/r$rep
  cases=(lk:2 rl:2 rl:3); r=$(( (rep-1) % 3 )); order=("${cases[@]:$r}" "${cases[@]:0:$r}")
  for c in "${order[@]}"; do b=${c%%:*}; w=${c##*:}
    echo "trace $b lookx=$w r$rep: $(DPLASMA_LOOKAHEAD=$w PARSEC_MCA_mca_pins=task_profiler PARSEC_MCA_profile_filename=$T/r$rep/dsyrk-$b$w timeout -s KILL 900 mpiexec $L $IB -x DPLASMA_LOOKAHEAD -x PARSEC_MCA_profile_filename -x PARSEC_MCA_mca_pins $B/prof-$b/tests/testing_dsyrk $G $A 2>&1 | grep gflops)"
  done
done
mkdir -p $DST && cp -r $T/* $DST/ && rm -rf $T && du -sh $DST
echo "TRACE DONE $(date)"
