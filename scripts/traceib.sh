#!/bin/bash
# PaRSEC traces, guyot 2 ranks over the HCA (same layout as sweepib.sh); traces written to node-local /tmp, then copied.
#SBATCH -p shared -w guyot -N 1 --ntasks=2 --ntasks-per-socket=1 --cpus-per-task=64 -t 01:00:00 -J pr10-ibtrace -o traceib-%j.out
ulimit -c 0
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
unset UCX_NET_DEVICES
B="${BENCH_DIR:?set BENCH_DIR to the benchmark directory}"; DST=$B/multinode/tracesib
L="-np 2 --map-by ppr:1:package:PE=32 --bind-to core"; G="-P 1 -c 32"
IB="--mca pml ucx -x UCX_TLS=self,rc_x -x UCX_NET_DEVICES=mlx5_5:1"
declare -A ARGS=([dsyrk]="-M 20000 -N 20000 -K 20000 -t 320" [dsyr2k]="-M 16000 -N 16000 -K 16000 -t 320" [dsymm]="-M 16000 -N 16000 -K 16000 -t 320")
T=/tmp/pr10-traces-$SLURM_JOB_ID
for rep in 1 2 3; do mkdir -p $T/r$rep; for k in dsyrk dsyr2k dsymm; do
  if (( rep % 2 )); then order="base pr"; else order="pr base"; fi
  for b in $order; do
    echo "trace ib $k $b r$rep: $(PARSEC_MCA_mca_pins=task_profiler PARSEC_MCA_profile_filename=$T/r$rep/$k-$b timeout -s KILL 900 mpiexec $L $IB -x PARSEC_MCA_profile_filename -x PARSEC_MCA_mca_pins $B/prof-$b/tests/testing_$k $G ${ARGS[$k]} -u L 2>&1 | grep gflops)"
    echo "untraced ib $k $b r$rep: $(timeout -s KILL 900 mpiexec $L $IB $B/prof-$b/tests/testing_$k $G ${ARGS[$k]} -u L 2>&1 | grep gflops)"
  done
done; done
mkdir -p $DST && cp -r $T/* $DST/ && rm -rf $T && du -sh $DST
echo "TRACE DONE $(date)"
