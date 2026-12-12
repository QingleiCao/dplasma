#!/bin/bash
# guyot, 2 processes (one per socket, 32 cores each, 1x2 grid): master (base) vs PR.
# net=ib : all inter-rank traffic forced through the ConnectX HCA mlx5_5 (UCX rc_mlx5, no shared memory)
# net=shm: control, Open MPI ob1 + shared-memory BTL
#SBATCH -p shared -w guyot -N 1 --ntasks=2 --ntasks-per-socket=1 --cpus-per-task=64 -t 02:30:00 -J pr10-ib -o sweepib-%j.out
ulimit -c 0
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
unset UCX_NET_DEVICES
B="${BENCH_DIR:?set BENCH_DIR to the benchmark directory}"
cd $B/multinode
OUT=${OUT:-resultsib.csv}; REPS=${REPS:-5}; NETS=${NETS:-"ib shm"}; KERNELS=${KERNELS:-"dsyrk dsyr2k dsymm zherk zher2k zhemm"}
TRACE=${TRACE:-1}
[ -f $OUT ] || echo "job,net,nproc,kernel,uplo,build,rep,time_s,gflops,maxrss_max_kb,maxrss_sum_kb,ib_rcv_mb,load1,ok" > $OUT
declare -A ARGS=(
  [dsyrk]="-M 20000 -N 20000 -K 20000 -t 320"
  [dsyr2k]="-M 16000 -N 16000 -K 16000 -t 320"
  [dsymm]="-M 16000 -N 16000 -K 16000 -t 320"
  [zherk]="-M 12000 -N 12000 -K 12000 -t 256"
  [zher2k]="-M 10000 -N 10000 -K 10000 -t 256"
  [zhemm]="-M 10000 -N 10000 -K 10000 -t 256"
)
L="-np 2 --map-by ppr:1:package:PE=32 --bind-to core"; G="-P 1 -c 32"
declare -A NET=(
  [ib]="--mca pml ucx -x UCX_TLS=self,rc_x -x UCX_NET_DEVICES=mlx5_5:1"
  [shm]="--mca pml ob1 --mca btl self,sm"
)
CNT=/sys/class/infiniband/mlx5_5/ports/1/counters/port_rcv_data   # 4-byte words
F='munge|psec|PMIx|component|^Host:|^Framework|^Component|^----|means that|used on your|that the|^\s*$'
echo "== $(hostname) $(date)"; lscpu | grep "Model name"
echo "== correctness (-x), both builds, both transports"
for n in $NETS; do for b in base pr; do for k in $KERNELS; do
  o=$(timeout -s KILL 300 mpiexec $L ${NET[$n]} $B/build-$b/tests/testing_$k $G -M 287 -N 283 -K 97 -t 19 -x 2>&1)
  echo "$n $b $k: pass=$(echo "$o" | grep -c PASSED) fail=$(echo "$o" | grep -ci FAILED) err=$(echo "$o" | grep -ciE 'signal|abort|ucs_handle_error')"
done; done; done
mpiexec $L ${NET[ib]} --report-bindings -x UCX_LOG_LEVEL=info $B/build-pr/tests/testing_dsyrk $G -M 2000 -N 2000 -K 2000 -t 200 -u L 2>&1 | grep -aE "bound|intra-node cfg"
echo "== timing sweep $(date)"
for rep in $(seq 1 $REPS); do
  for n in $NETS; do
    for k in $KERNELS; do
      for u in L U; do
        if (( rep % 2 )); then order="base pr"; else order="pr base"; fi
        for b in $order; do
          ld=$(cut -d' ' -f1 /proc/loadavg); c0=$(cat $CNT)
          o=$(timeout -s KILL 600 mpiexec $L ${NET[$n]} python3 -I $B/rss.py $B/build-$b/tests/testing_$k $G ${ARGS[$k]} -u $u 2>&1)
          ib=$(( ($(cat $CNT) - c0) * 4 / 1000000 ))
          t=$(echo "$o" | awk '/TIME\(s\)/{print $3}'); g=$(echo "$o" | awk '/gflops/{print $(NF-1)}')
          mx=$(echo "$o" | awk '/maxrss_kb/{if($3>m)m=$3}END{print m+0}'); sm=$(echo "$o" | awk '/maxrss_kb/{s+=$3}END{print s+0}')
          ok=1; echo "$o" | grep -avE "$F" | grep -qiE "oneMKL ERROR|error|abort|signal" && ok=0
          echo "$SLURM_JOB_ID,$n,2,$k,$u,$b,$rep,$t,$g,$mx,$sm,$ib,$ld,$ok" >> $OUT
        done
      done
    done
  done
done
echo "== sweep done $(date)"
if [ "$TRACE" = 1 ]; then
  T=$B/multinode/tracesib
  for rep in 1 2 3; do mkdir -p $T/r$rep; for k in dsyrk dsyr2k dsymm; do
    if (( rep % 2 )); then order="base pr"; else order="pr base"; fi
    for b in $order; do
      echo "trace ib $k $b r$rep: $(PARSEC_MCA_mca_pins=task_profiler PARSEC_MCA_profile_filename=$T/r$rep/$k-$b timeout -s KILL 900 mpiexec $L ${NET[ib]} -x PARSEC_MCA_profile_filename -x PARSEC_MCA_mca_pins $B/prof-$b/tests/testing_$k $G ${ARGS[$k]} -u L 2>&1 | grep gflops)"
    done
  done; done
fi
echo "ALL DONE $(date)"
