#!/bin/bash
# Rank-local gate prototype vs PR #10 on guyot, 2 ranks over the HCA (same layout as sweepib.sh / sweeplk.sh).
# build-lk = PR #10 + EXPERIMENT-ONLY window override; build-rl = build-lk + EXPERIMENT-ONLY rank-local gate in zsyrk_LN/UN.
# Neither is part of the PR.
#SBATCH -p shared -w guyot -N 1 --ntasks=2 --ntasks-per-socket=1 --cpus-per-task=64 -t 02:00:00 -J pr10-rl -o sweeprl-%j.out
ulimit -c 0
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
unset UCX_NET_DEVICES
B="${BENCH_DIR:?set BENCH_DIR}"
cd $B/multinode
OUT=${OUT:-resultsrl.csv}; REPS=${REPS:-7}; KERNELS=${KERNELS:-"dsyrk"}
CASES=${CASES:-"lk:2 lk:3 rl:2 rl:3"}   # build:window, interleaved with master (base)
[ -f $OUT ] || echo "job,kernel,uplo,build,lookx,rep,time_s,gflops,maxrss_max_kb,maxrss_sum_kb,ok" > $OUT
declare -A ARGS=([dsyrk]="-M 20000 -N 20000 -K 20000 -t 320" [zherk]="-M 12000 -N 12000 -K 12000 -t 256")
L="-np 2 --map-by ppr:1:package:PE=32 --bind-to core"; G="-P 1 -c 32"
IB="--mca pml ucx -x UCX_TLS=self,rc_x -x UCX_NET_DEVICES=mlx5_5:1"
F='munge|psec|PMIx|component|^Host:|^Framework|^Component|^----|means that|used on your|that the|^\s*$'
echo "== $(hostname) $(date)"
echo "== correctness (-x) with forced windows"
for w in 1 2 3; do for k in $KERNELS; do
  o=$(DPLASMA_LOOKAHEAD=$w timeout -s KILL 300 mpiexec $L $IB -x DPLASMA_LOOKAHEAD $B/build-rl/tests/testing_$k $G -M 287 -N 283 -K 97 -t 19 -x 2>&1)
  echo "rl lookx=$w $k: pass=$(echo "$o" | grep -c PASSED) fail=$(echo "$o" | grep -ci FAILED) err=$(echo "$o" | grep -ciE 'signal|abort|ucs_handle_error')"
done; done
run() { # kernel uplo build lookx rep
  local exe=$B/build-$3/tests/testing_$1 envx=""
  [ "$3" != base ] && envx="-x DPLASMA_LOOKAHEAD"
  o=$(DPLASMA_LOOKAHEAD=$4 timeout -s KILL 600 mpiexec $L $IB $envx python3 -I $B/rss.py $exe $G ${ARGS[$1]} -u $2 2>&1)
  t=$(echo "$o" | awk '/TIME\(s\)/{print $3}'); g=$(echo "$o" | awk '/gflops/{print $(NF-1)}')
  mx=$(echo "$o" | awk '/maxrss_kb/{if($3>m)m=$3}END{print m+0}'); sm=$(echo "$o" | awk '/maxrss_kb/{s+=$3}END{print s+0}')
  ok=1; echo "$o" | grep -avE "$F" | grep -qiE "oneMKL ERROR|error|abort|signal" && ok=0
  echo "$SLURM_JOB_ID,$1,$2,$3,$4,$5,$t,$g,$mx,$sm,$ok" >> $OUT
}
echo "== timing $(date)"
C=($CASES)
for rep in $(seq 1 $REPS); do
  rot=( "${C[@]:$(( (rep-1) % ${#C[@]} ))}" "${C[@]:0:$(( (rep-1) % ${#C[@]} ))}" )
  for k in $KERNELS; do for u in L U; do
    run $k $u base 0 $rep
    for c in "${rot[@]}"; do run $k $u ${c%%:*} ${c##*:} $rep; done
  done; done
done
echo "ALL DONE $(date)"
