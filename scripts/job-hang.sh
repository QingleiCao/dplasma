#!/bin/bash
#SBATCH -J getrf18-hang
#SBATCH -p shared
#SBATCH -w histamine0
#SBATCH --exclusive
#SBATCH --ntasks=4
#SBATCH -t 01:30:00
#SBATCH -o /home/qcao3/dplasma/build-getrf18/results/job-%j.out
# getrf_qrf on 4 ranks x 16 threads on one node hung 2/20 on both base and fixb in job 77665 (caffeine).
# Rerun that configuration and, when a run is still going after 60 s (normal: < 1 s), take a backtrace
# of every thread of every rank with gdb, then kill it. At most 2 captures per build.
source /home/qcao3/dplasma/build-getrf18/common.sh
step "node $(hostname), $(nproc) cpus: $(taskset -pc $$ | cut -d: -f2)"
for v in base fixb; do
  B=$T/cpu-$v/tests/testing_dgetrf_qrf; caught=0; ok=0; n=0
  while [ $n -lt 40 ] && [ $caught -lt 2 ]; do
    n=$((n+1)); L=$R/hang-$v.$n.log
    $MPIEXEC -n 4 --bind-to none $B -N 378 -t 19 -i 7 -P 1 -x -g 0 -c 16 > $L 2>&1 &
    M=$!; s=0
    while kill -0 $M 2>/dev/null && [ $s -lt 60 ]; do sleep 1; s=$((s+1)); done
    if kill -0 $M 2>/dev/null; then
      caught=$((caught+1)); echo "$v run $n still running after 60 s: capturing"
      for p in $(pgrep -u $USER -f "^$B"); do
        gdb -batch -p $p -ex "set pagination off" -ex "thread apply all bt 15" > $R/hang-$v.$n.gdb.$p.txt 2>&1
      done
      kill -9 $M; pkill -9 -u $USER -f "^$B"; sleep 2
    else
      wait $M; rc=$?; grep -qE "is CORRECT" $L && ok=$((ok+1)); echo "$v run $n rc=$rc $(grep -oE 'Solution with b is [A-Za-z]+' $L)"
    fi
  done
  echo "SUMMARY $v: runs=$n finished_correct=$ok hung=$caught"
done
step done
