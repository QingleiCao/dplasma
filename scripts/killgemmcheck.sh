#!/bin/bash
# The -x check of testing_dgemm recomputes the product serially: at N >= 30000 it cannot finish within the run's timeout.
# While jobs 81118 (methane) and 81094 (guyot) run, kill their full-size dgemm -x runs so that the jobs move on;
# the dgemm checks are rerun at N=10000 (gpuc.sh). Each kill is logged.
T=/home/qcao3/dplasma/build-parsec-bump
while :; do alive=0
  for j in 81118 81094; do squeue -h -j $j -t R 2>/dev/null | grep -q . || continue; alive=1
    out=$(timeout 40 srun --jobid=$j --overlap -n1 -c1 --mem=0 bash -c 'p=$(pgrep -f "tests/testing_dgem[m] .* -[MN] [3-9][0-9]{4} .* -x "); [ -n "$p" ] && { ps -o args= -p $p | grep -oE "cuda-(before|after)/tests/testing_dgemm.*-x" | head -1; kill -KILL $p; }' 2>/dev/null)
    [ -n "$out" ] && echo "$(date -u +%FT%TZ) job $j killed: $out" >> $T/logs/gemm-check-kills.txt
  done
  [ $alive = 1 ] || break; sleep 15
done
