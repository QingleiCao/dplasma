#!/bin/bash
# Correctness of the rank-local gate prototype (build-rl, EXPERIMENT ONLY) for dsyrk on several process grids
# and forced windows, shared memory on one node. Compares against the PR build (build-lk) on the same cases.
#SBATCH -p shared -w methane -N 1 --ntasks=4 --cpus-per-task=16 -t 01:00:00 -J pr10-rlchk -o rlcheck-%j.out
ulimit -c 0
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
unset UCX_NET_DEVICES
B="${BENCH_DIR:?set BENCH_DIR}"
NET="--mca pml ob1 --mca btl self,sm"
echo "== $(hostname) $(date)"
for build in rl lk; do
for g in "2 1" "2 2" "4 2" "4 1" "4 4"; do set -- $g; np=$1; P=$2
  for w in 1 2 3; do
    for sz in "-M 287 -N 283 -K 97 -t 19" "-M 1000 -N 1000 -K 700 -t 50"; do
      o=$(DPLASMA_LOOKAHEAD=$w timeout -s KILL 300 mpiexec -np $np --map-by ppr:$np:node:PE=8 --bind-to core $NET -x DPLASMA_LOOKAHEAD \
          $B/build-$build/tests/testing_dsyrk -P $P -c 8 $sz -x 2>&1)
      echo "$build np=$np P=$P lookx=$w [$sz]: pass=$(echo "$o" | grep -c PASSED) fail=$(echo "$o" | grep -ci FAILED) err=$(echo "$o" | grep -ciE 'signal|abort|ucs_handle_error|deadlock')"
    done
  done
done; done
echo "CHECK DONE $(date)"
