#!/bin/bash
# Rank-local gate prototype vs PR #10 vs master on methane, 4 ranks (2 per socket, 9 cores each, shared memory),
# process grids 2x2, 1x4, 4x1. build-lk = PR #10 + EXPERIMENT-ONLY window override; build-rl = build-lk +
# EXPERIMENT-ONLY rank-local gate in zsyrk_LN/UN. Neither is part of the PR.
# Then PaRSEC traces of SYRK L on the 2x2 and 1x4 grids (PR vs prototype, window 2), written to node-local /tmp.
#SBATCH -p shared -w methane -N 1 --ntasks=4 --ntasks-per-socket=2 --cpus-per-task=18 -t 03:00:00 -J pr10-rl4 -o sweeprl4-%j.out
ulimit -c 0
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
unset UCX_NET_DEVICES
B="${BENCH_DIR:?set BENCH_DIR}"
cd $B/multinode
OUT=${OUT:-resultsrl4.csv}; REPS=${REPS:-7}; GRIDS=${GRIDS:-"2 1 4"}   # values of P (Q = 4/P)
CASES=${CASES:-"lk:2 lk:3 rl:2 rl:3"}                                   # build:window, interleaved with master (base)
[ -f $OUT ] || echo "job,grid,kernel,uplo,build,lookx,rep,time_s,gflops,maxrss_max_kb,maxrss_sum_kb,ok" > $OUT
A="-M 20000 -N 20000 -K 20000 -t 320"
L="-np 4 --map-by ppr:2:package:PE=9 --bind-to core --mca pml ob1 --mca btl self,sm"
F='munge|psec|PMIx|component|^Host:|^Framework|^Component|^----|means that|used on your|that the|^\s*$'
echo "== $(hostname) $(date)"; lscpu | grep 'Model name'
run() { # P uplo build lookx rep
  local P=$1 exe=$B/build-$3/tests/testing_dsyrk envx=""
  [ "$3" != base ] && envx="-x DPLASMA_LOOKAHEAD"
  o=$(DPLASMA_LOOKAHEAD=$4 timeout -s KILL 600 mpiexec $L $envx python3 -I $B/rss.py $exe -P $P -c 9 $A -u $2 2>&1)
  t=$(echo "$o" | awk '/TIME\(s\)/{print $3}'); g=$(echo "$o" | awk '/gflops/{print $(NF-1)}')
  mx=$(echo "$o" | awk '/maxrss_kb/{if($3>m)m=$3}END{print m+0}'); sm=$(echo "$o" | awk '/maxrss_kb/{s+=$3}END{print s+0}')
  ok=1; echo "$o" | grep -avE "$F" | grep -qiE "oneMKL ERROR|error|abort|signal" && ok=0
  echo "$SLURM_JOB_ID,${P}x$((4/P)),dsyrk,$2,$3,$4,$5,$t,$g,$mx,$sm,$ok" >> $OUT
}
echo "== timing $(date)"
C=($CASES)
for rep in $(seq 1 $REPS); do
  rot=( "${C[@]:$(( (rep-1) % ${#C[@]} ))}" "${C[@]:0:$(( (rep-1) % ${#C[@]} ))}" )
  for P in $GRIDS; do for u in L U; do
    run $P $u base 0 $rep
    for c in "${rot[@]}"; do run $P $u ${c%%:*} ${c##*:} $rep; done
  done; done
done
echo "TIMING DONE $(date)"
T=/tmp/pr10-tracesrl4-$SLURM_JOB_ID; DST=$B/multinode/tracesrl4
for rep in 1 2 3; do mkdir -p $T/r$rep
  for P in 2 1; do
    if (( rep % 2 )); then order="lk rl"; else order="rl lk"; fi
    for b in $order; do
      echo "trace ${P}x$((4/P)) $b r$rep: $(DPLASMA_LOOKAHEAD=2 PARSEC_MCA_mca_pins=task_profiler PARSEC_MCA_profile_filename=$T/r$rep/dsyrk-g${P}-$b timeout -s KILL 900 mpiexec $L -x DPLASMA_LOOKAHEAD -x PARSEC_MCA_profile_filename -x PARSEC_MCA_mca_pins $B/prof-$b/tests/testing_dsyrk -P $P -c 9 $A -u L 2>&1 | grep gflops)"
    done
  done
done
mkdir -p $DST && cp -r $T/* $DST/ && rm -rf $T && du -sh $DST
echo "ALL DONE $(date)"
