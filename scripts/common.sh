# Shared helpers for the issue-18 jobs. Sourced by job-*.sh.
T=/home/qcao3/dplasma/build-getrf18
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
MPIEXEC=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/openmpi-5.0.5-24tp3ez2epnadfl3x57bpvg5epgjshqh/bin/mpiexec
ulimit -c 0
R=$T/results/$SLURM_JOB_ID; mkdir -p $R
echo "0,0,0,0" > $R/onecore
step() { echo "=== $(date +%T) $*"; }
# rep <label> <nruns> <cmd...>: run the command nruns times, keep every log, and print one line:
# label, CORRECT / suspicious / other (neither line, e.g. crash or hang), and the return codes seen.
# getrf_1d prints "Solution is ...", getrf_qrf "Solution with b is ...".
rep() {
  local lab=$1 n=$2 i rc; shift 2; local ok=0 bad=0 oth=0 rcs=""
  for i in $(seq 1 $n); do
    timeout -s KILL 180 "$@" > $R/$lab.$i.log 2>&1; rc=$?
    if grep -qE "Solution (with b )?is suspicious" $R/$lab.$i.log; then bad=$((bad+1));
    elif grep -qE "Solution (with b )?is CORRECT" $R/$lab.$i.log; then ok=$((ok+1));
    else oth=$((oth+1)); fi
    rcs="$rcs $rc"
  done
  printf "%-34s correct=%2d suspicious=%2d other=%2d  rc:%s\n" $lab $ok $bad $oth "$rcs"
}
