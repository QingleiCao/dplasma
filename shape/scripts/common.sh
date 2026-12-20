# Shared helpers for the JDF shape-migration A/B runs. before = cuda-before (f08893e3, PR #191), after = cuda-after (branch jdf-shape); both PaRSEC 505a6312.
T=/home/qcao3/dplasma/build-jdf-shape
ulimit -c 0
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
unset UCX_NET_DEVICES SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU
# physical cores in this job's cpuset
ncores() { python3 -I - <<'PY'
import os
s=set()
for c in os.sched_getaffinity(0):
    b=f"/sys/devices/system/cpu/cpu{c}/topology/"
    s.add((open(b+"physical_package_id").read().strip(), open(b+"core_id").read().strip()))
print(len(s))
PY
}
busy() { read -r _ a b c d e f g h _ < /proc/stat; local t1=$((a+b+c+d+e+f+g+h)) i1=$((d+e)); sleep 2
  read -r _ a b c d e f g h _ < /proc/stat; awk -v i=$((d+e-i1)) -v t=$((a+b+c+d+e+f+g+h-t1)) 'BEGIN{printf "%.3f", 1-i/t}'; }
# one timed run: onerun <stage> <config> <version> <rep> <timeout> <cmd with @B@ for the build dir>
onerun() { local st=$1 cf=$2 v=$3 rep=$4 to=$5; shift 5; local cmd="${*//@B@/$T/cuda-$v}"; local log=$L/$cf-$v-r$rep.log
  local ld=$(busy) t0=$(date +%s.%N)
  timeout -s KILL $to bash -c "$cmd" > $log 2>&1; local rc=$?
  local wall=$(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1f", b-a}')
  local tm=$(grep -a -m1 'TIME(s)' $log | awk '{print $3}') gf=$(grep -a -m1 'TIME(s)' $log | grep -oE '[0-9.]+ gflops' | head -1 | awk '{print $1}')
  local good=$(grep -a -ciE 'is CORRECT|PASSED' $log) bad=$(grep -a -ciE 'suspicious|incorrect|is WRONG|FAILED' $log)
  local err=$(grep -a -m1 -iE 'segmentation|signal [0-9]|abort|assert|error' $log | tr ',' ';' | cut -c1-100)
  echo "$st,$cf,$v,$rep,$tm,$gf,$rc,$wall,$ld,$good,$bad,$err" >> $CSV; }
# ab <stage> <config> <reps> <timeout> <cmd>: interleaved A/B, order alternating per repetition; then one -x run each (rep=check)
ab() { local st=$1 cf=$2 reps=$3 to=$4; shift 4; local rep order v
  for rep in $(seq 1 $reps); do if (( rep % 2 )); then order="before after"; else order="after before"; fi
    for v in $order; do onerun $st $cf $v $rep $to "$@"; done; done
  # the check: -x goes with the tester's options, i.e. before the "--" that starts PaRSEC's
  local c="$*"; if [[ "$c" == *" -- "* ]]; then c="${c/ -- / -x -- }"; else c="$c -x"; fi
  [ -n "$NOCHECK" ] || for v in before after; do onerun $st $cf $v check $((to*2)) "$c"; done; }
csvhead() { [ -f $CSV ] || echo "stage,config,version,rep,time_s,gflops,rc,wall_s,busy_before,correct_lines,bad_lines,first_error" > $CSV; }
# serialized ctest in a build dir: runctest <version> <tag> <ctest args...>
runctest() { local v=$1 tag=$2; shift 2; cd $T/cuda-$v
  flock $T/cuda-$v/.ctest.lock timeout -k 30 ${CTEST_LIMIT:-7200} ctest --timeout ${CTEST_TIMEOUT:-600} --output-on-failure "$@" > $L/ctest-$tag-$v.log 2>&1
  echo "ctest $tag $v rc=$? | $(grep -oE '[0-9]+% tests passed.*' $L/ctest-$tag-$v.log) | $(grep -oE 'Total Test time.*' $L/ctest-$tag-$v.log) | $(date -u +%T)" >> $S
  cp Testing/Temporary/LastTest.log $L/ctest-$tag-$v.LastTest.log 2>/dev/null; cd $T; }
