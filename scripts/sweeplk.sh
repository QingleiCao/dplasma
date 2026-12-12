#!/bin/bash
# Look-ahead window sweep on guyot, 2 ranks over the HCA (same layout as sweepib.sh).
# build-lk = PR #10 + an EXPERIMENT-ONLY env override DPLASMA_LOOKAHEAD of dplasma_aux_getGEMMLookahead (not in the PR).
#SBATCH -p shared -w guyot -N 1 --ntasks=2 --ntasks-per-socket=1 --cpus-per-task=64 -t 02:00:00 -J pr10-lk -o sweeplk-%j.out
ulimit -c 0
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
unset UCX_NET_DEVICES
B="${BENCH_DIR:?set BENCH_DIR to the benchmark directory}"
cd $B/multinode
OUT=${OUT:-resultslk.csv}; REPS=${REPS:-5}; WINDOWS=${WINDOWS:-"2 3 4 6 8 16 32 64"}; KERNELS=${KERNELS:-"dsyrk zherk"}
[ -f $OUT ] || echo "job,kernel,uplo,build,lookx,rep,time_s,gflops,maxrss_max_kb,maxrss_sum_kb,ok" > $OUT
declare -A ARGS=([dsyrk]="-M 20000 -N 20000 -K 20000 -t 320" [zherk]="-M 12000 -N 12000 -K 12000 -t 256")
L="-np 2 --map-by ppr:1:package:PE=32 --bind-to core"; G="-P 1 -c 32"
IB="--mca pml ucx -x UCX_TLS=self,rc_x -x UCX_NET_DEVICES=mlx5_5:1"
F='munge|psec|PMIx|component|^Host:|^Framework|^Component|^----|means that|used on your|that the|^\s*$'
echo "== $(hostname) $(date)"
echo "== correctness (-x) with forced windows"
for w in 1 2 3 5 16; do for k in $KERNELS; do
  o=$(DPLASMA_LOOKAHEAD=$w timeout -s KILL 300 mpiexec $L $IB -x DPLASMA_LOOKAHEAD $B/build-lk/tests/testing_$k $G -M 287 -N 283 -K 97 -t 19 -x 2>&1)
  echo "lookx=$w $k: pass=$(echo "$o" | grep -c PASSED) fail=$(echo "$o" | grep -ci FAILED) err=$(echo "$o" | grep -ciE 'signal|abort|ucs_handle_error')"
done; done
run() { # kernel uplo build lookx rep
  local exe=$B/build-$3/tests/testing_$1 envx=""
  [ "$3" = lk ] && envx="-x DPLASMA_LOOKAHEAD"
  o=$(DPLASMA_LOOKAHEAD=$4 timeout -s KILL 600 mpiexec $L $IB $envx python3 -I $B/rss.py $exe $G ${ARGS[$1]} -u $2 2>&1)
  t=$(echo "$o" | awk '/TIME\(s\)/{print $3}'); g=$(echo "$o" | awk '/gflops/{print $(NF-1)}')
  mx=$(echo "$o" | awk '/maxrss_kb/{if($3>m)m=$3}END{print m+0}'); sm=$(echo "$o" | awk '/maxrss_kb/{s+=$3}END{print s+0}')
  ok=1; echo "$o" | grep -avE "$F" | grep -qiE "oneMKL ERROR|error|abort|signal" && ok=0
  echo "$SLURM_JOB_ID,$1,$2,$3,$4,$5,$t,$g,$mx,$sm,$ok" >> $OUT
}
echo "== timing $(date)"
W=($WINDOWS)
for rep in $(seq 1 $REPS); do
  # rotate the window order each repetition so no window always runs first
  rot=( "${W[@]:$(( (rep-1) % ${#W[@]} ))}" "${W[@]:0:$(( (rep-1) % ${#W[@]} ))}" )
  for k in $KERNELS; do for u in L U; do
    run $k $u base 0 $rep
    for w in "${rot[@]}"; do run $k $u lk $w $rep; done
  done; done
done
echo "ALL DONE $(date)"
