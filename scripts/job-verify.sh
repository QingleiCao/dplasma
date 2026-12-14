#!/bin/bash
#SBATCH -J getrf18-verify
#SBATCH -p shared
#SBATCH -w caffeine
#SBATCH --exclusive
#SBATCH --ntasks=4
#SBATCH -t 02:00:00
#SBATCH -o /home/qcao3/dplasma/build-getrf18/results/job-%j.out
# Issue #18: test the hypothesis (helpers still writing after thread 0 publishes the panel), then verify the fix.
# Builds (all CPU-only, d, RelWithDebInfo, PaRSEC 98debcdef):
#   base   = master 93f94d24             fixb   = base + closing barrier (the fix)
#   dly    = base + test-only delay      fixdly = fixb + test-only delay
# dly/fixdly: GETRF_HELPER_DELAY_US delays helper threads right before their post-rendezvous work in
# rectil; GETRF_TEST_LAPACK=1 stores A in LAPACK layout so the panel runs reclap instead of rectil.
source /home/qcao3/dplasma/build-getrf18/common.sh
step "node $(hostname), $(nproc) cpus: $(taskset -pc $$ | cut -d: -f2)"
for v in base fixb dly fixdly; do eval B_$v=$T/cpu-$v/tests; done
CI="-N 378 -t 19 -P 1 -x -v=5 -g 0"
SMALL="-N 20 -t 2 -x -g 0"
OC="-- --mca bind_map file:$R/onecore"

step "A. causality: threads on their own cores, helper delay injected (rectil)"
GETRF_HELPER_DELAY_US=0    rep A-dly-delay0        10 $B_dly/testing_dgetrf_1d    $CI -c 8
GETRF_HELPER_DELAY_US=2000 rep A-dly-delay2ms      10 $B_dly/testing_dgetrf_1d    $CI -c 8
GETRF_HELPER_DELAY_US=0    rep A-fixdly-delay0     10 $B_fixdly/testing_dgetrf_1d $CI -c 8
GETRF_HELPER_DELAY_US=2000 rep A-fixdly-delay2ms   10 $B_fixdly/testing_dgetrf_1d $CI -c 8
GETRF_HELPER_DELAY_US=2000 rep A-dly-qrf-delay2ms  10 $B_dly/testing_dgetrf_qrf    -N 378 -t 19 -i 7 -x -g 0 -c 8
GETRF_HELPER_DELAY_US=2000 rep A-fixdly-qrf-delay2ms 10 $B_fixdly/testing_dgetrf_qrf -N 378 -t 19 -i 7 -x -g 0 -c 8

step "B. LAPACK layout (reclap), 4 threads on one core"
GETRF_TEST_LAPACK=1 rep B-dly-lap-unbound      5 $B_dly/testing_dgetrf_1d    $SMALL -c 4
GETRF_TEST_LAPACK=1 rep B-fixdly-lap-unbound   5 $B_fixdly/testing_dgetrf_1d $SMALL -c 4
GETRF_TEST_LAPACK=1 rep B-dly-lap-onecore     10 $B_dly/testing_dgetrf_1d    $SMALL -c 4 $OC
GETRF_TEST_LAPACK=1 rep B-fixdly-lap-onecore  10 $B_fixdly/testing_dgetrf_1d $SMALL -c 4 $OC
GETRF_TEST_LAPACK=1 rep B-dly-lap-CI-onecore  10 $B_dly/testing_dgetrf_1d    $CI -c 4 $OC
GETRF_TEST_LAPACK=1 rep B-fixdly-lap-CI-onecore 10 $B_fixdly/testing_dgetrf_1d $CI -c 4 $OC

step "C. pristine builds: base vs fix"
rep C-base-1d-onecore        10 $B_base/testing_dgetrf_1d  $SMALL -c 4 $OC
rep C-fixb-1d-onecore        30 $B_fixb/testing_dgetrf_1d  $SMALL -c 4 $OC
rep C-base-qrf-onecore       10 $B_base/testing_dgetrf_qrf $SMALL -c 4 $OC
rep C-fixb-qrf-onecore       30 $B_fixb/testing_dgetrf_qrf $SMALL -c 4 $OC
rep C-base-1d-CI-onecore     10 $B_base/testing_dgetrf_1d  $CI -c 4 $OC
rep C-fixb-1d-CI-onecore     30 $B_fixb/testing_dgetrf_1d  $CI -c 4 $OC
rep C-base-qrf-CI-onecore    10 $B_base/testing_dgetrf_qrf -N 378 -t 19 -i 7 -x -g 0 -c 4 $OC
rep C-fixb-qrf-CI-onecore    30 $B_fixb/testing_dgetrf_qrf -N 378 -t 19 -i 7 -x -g 0 -c 4 $OC
rep C-base-1d-mpi-shared     40 $MPIEXEC -n 4 --bind-to none $B_base/testing_dgetrf_1d $CI -c 16
rep C-fixb-1d-mpi-shared     40 $MPIEXEC -n 4 --bind-to none $B_fixb/testing_dgetrf_1d $CI -c 16
rep C-base-qrf-mpi-shared    20 $MPIEXEC -n 4 --bind-to none $B_base/testing_dgetrf_qrf -N 378 -t 19 -i 7 -P 1 -x -g 0 -c 16
rep C-fixb-qrf-mpi-shared    20 $MPIEXEC -n 4 --bind-to none $B_fixb/testing_dgetrf_qrf -N 378 -t 19 -i 7 -P 1 -x -g 0 -c 16
rep C-base-1d-mpi-ownCores   10 $MPIEXEC -n 4 --map-by slot:PE=3 --bind-to core $B_base/testing_dgetrf_1d $CI -c 3
rep C-fixb-1d-mpi-ownCores   10 $MPIEXEC -n 4 --map-by slot:PE=3 --bind-to core $B_fixb/testing_dgetrf_1d $CI -c 3

step "D. CI's non-GPU ctest, base then fixb"
for v in base fixb; do
  (cd $T/cpu-$v && ctest --output-on-failure -R 'launcher|dplasma' -E lowmem -LE '^gpu$' --timeout 600 > $R/ctest-$v.log 2>&1)
  echo "ctest $v rc=$? : $(grep -E 'tests passed|tests failed' $R/ctest-$v.log)"; grep -E '\(Failed\)|\(Timeout\)|\(SEGFAULT\)|aborted' $R/ctest-$v.log
done

step "E. performance, own cores, 1 rank, no check: alternate base/fixb, 3 launches x 5 runs each"
perf() {  # <label> <args...>
  local lab=$1; shift
  for l in 1 2 3; do for v in base fixb; do
    eval B=\$B_$v
    timeout -s KILL 600 $B/$lab "$@" --nruns 5 > $R/perf-$lab-$v-$l-$(echo "$@" | tr ' ' '_').log 2>&1
    echo "perf $lab $v launch=$l $* : $(awk -F: '/\[\*\*\*\*\] TIME/{split($3,a," "); printf "%s ", a[1]}' $R/perf-$lab-$v-$l-$(echo "$@" | tr ' ' '_').log)"
  done; done
}
perf testing_dgetrf_1d  -N 2000 -t 100 -c 12 -g 0
perf testing_dgetrf_1d  -N 8000 -t 200 -c 12 -g 0
perf testing_dgetrf_qrf -N 4000 -t 200 -i 40 -c 12 -g 0
step done
