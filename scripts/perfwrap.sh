#!/bin/bash
# perfwrap.sh stat|record <prefix> <command...>: run one MPI rank under perf; output in <prefix>.<host>.<pid>.{stat,data}
m=$1; p=$2.$(hostname -s).$$; shift 2
if [ $m = stat ]; then exec perf stat -x, -e instructions:u,cycles:u,instructions:k,cycles:k,task-clock -o $p.stat "$@"
else exec perf record -q -F 499 -g -o $p.data "$@"; fi
