#!/bin/bash
# PaRSEC traces of SYRK L on guyot (2 ranks over the HCA), experiment build prof-lk at lookX = 2 and 3.
#SBATCH -p shared -w guyot -N 1 --ntasks=2 --ntasks-per-socket=1 --cpus-per-task=64 -t 01:00:00 -J pr10-lktrace -o tracelk-%j.out
ulimit -c 0
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
unset UCX_NET_DEVICES
B="${BENCH_DIR:?set BENCH_DIR to the benchmark directory}"; DST=$B/multinode/tracesib_lk
L="-np 2 --map-by ppr:1:package:PE=32 --bind-to core"; G="-P 1 -c 32"
IB="--mca pml ucx -x UCX_TLS=self,rc_x -x UCX_NET_DEVICES=mlx5_5:1"
A="-M 20000 -N 20000 -K 20000 -t 320 -u L"
T=/tmp/pr10-traceslk-$SLURM_JOB_ID
for rep in 1 2 3; do mkdir -p $T/r$rep
  if (( rep % 2 )); then order="2 3"; else order="3 2"; fi
  for w in $order; do
    echo "trace lookx=$w r$rep: $(DPLASMA_LOOKAHEAD=$w PARSEC_MCA_mca_pins=task_profiler PARSEC_MCA_profile_filename=$T/r$rep/dsyrk-w$w timeout -s KILL 900 mpiexec $L $IB -x DPLASMA_LOOKAHEAD -x PARSEC_MCA_profile_filename -x PARSEC_MCA_mca_pins $B/prof-lk/tests/testing_dsyrk $G $A 2>&1 | grep gflops)"
  done
done
mkdir -p $DST && cp -r $T/* $DST/ && rm -rf $T && du -sh $DST
echo "TRACE DONE $(date)"
