#!/bin/bash
#SBATCH -J getrf18-trace
#SBATCH -p shared
#SBATCH -w histamine0
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH -t 01:00:00
#SBATCH -o /home/qcao3/dplasma/build-getrf18/results/job-%j.out
# Race window and join cost, measured: every panel thread timestamps its entry, the end of its own work and
# its return in CORE_zgetrf_rectil (test-only builds trbase = master + timestamps, trfix = fix + timestamps).
# One rank; base and fix alternated launch by launch; each launch writes $R/tr-<cfg>-<v>-<i>/trace.<pid>.txt.
source /home/qcao3/dplasma/build-getrf18/common.sh
step "node $(hostname), $(nproc) cpus: $(taskset -pc $$ | cut -d: -f2)"
run() {  # <cfg> <nlaunch> <prog> <args...>
  local cfg=$1 n=$2 prog=$3 i v; shift 3
  for i in $(seq 1 $n); do for v in trbase trfix; do
    local d=$R/tr-$cfg-$v-$i; mkdir -p $d
    GETRF_TRACE_DIR=$d timeout -s KILL 300 $T/cpu-$v/tests/$prog "$@" > $d/stdout.log 2>&1; local rc=$?
    echo "$cfg $v launch=$i rc=$rc $(grep -m1 -oE 'Solution (with b )?is [A-Za-z]+' $d/stdout.log) records=$(cat $d/trace.*.txt 2>/dev/null | wc -l)"
  done; done
}
OC="-- --mca bind_map 0,0,0,0"
run 1d-own-378   5 testing_dgetrf_1d  -N 378 -t 19 -x -g 0 -c 8
run 1d-one-378   5 testing_dgetrf_1d  -N 378 -t 19 -x -g 0 -c 4 $OC
run 1d-own-4000  5 testing_dgetrf_1d  -N 4000 -t 200 -x -g 0 -c 12
run qrf-own-378  5 testing_dgetrf_qrf -N 378 -t 19 -i 7 -x -g 0 -c 8
run qrf-one-378  5 testing_dgetrf_qrf -N 378 -t 19 -i 7 -x -g 0 -c 4 $OC
step done
