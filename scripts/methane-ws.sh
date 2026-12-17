#!/bin/bash
# methane (A100-PCIE-40GB), run directly: the per-run QR workspaces (fix of the review finding) against the PR head d77c5c9e.
# new = cuda-after rebuilt with the fix; old/new QR binaries = repro-wsize/repro_dgeqrf2-d77c5c9e and repro_dgeqrf2
# (testing_dgeqrf plus the REPRO options, statically linked; without REPRO_* set they run testing_dgeqrf unchanged).
ulimit -c 0
T=/home/qcao3/dplasma/build-combo; L=$T/logs/ws; S=$L/methane-summary.txt; R=$T/repro-wsize
mkdir -p $L
for v in $(env | grep -oE '^(PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
echo "# host $(hostname) $(nvidia-smi -L | head -1) start $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg) src $(git -C $T/src-after rev-parse --short=8 HEAD)+fix" > $S
run() { local n=$1; shift; local t0=$(date +%s.%N); timeout -k 30 600 "$@" > $L/methane-$n.log 2>&1; local rc=$?
  echo "$n rc=$rc $(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1fs", b-a}') | $(grep -m1 -oE '[0-9.]+ gflops' $L/methane-$n.log) | $(grep -cE 'is CORRECT' $L/methane-$n.log) correct, $(grep -cE 'suspicious' $L/methane-$n.log) suspicious | $(grep -m1 -iE 'segmentation|signal|abort|workspaces' $L/methane-$n.log | cut -c1-90)" >> $S; }
# 1. the reproducer, four cases x 3, with the fix
LOGDIR=$R/logs-fix BIN=$R/repro_dgeqrf2 $R/run.sh all
echo "reproducer with the fix: $(grep -c 'PASSED' $R/logs-fix/summary.txt) PASSED, $(grep -c 'FAILED' $R/logs-fix/summary.txt) FAILED (see repro-wsize/logs-fix/summary.txt)" >> $S
# 2. QR correctness with the fix, the three shapes of the report
B=$T/cuda-after
i=0; for shape in "-M 1940 -N 1300 -K 97 -t 320" "-N 4096 -t 256 -i 32" "-M 8192 -N 4096 -t 256 -i 32"; do i=$((i+1))
  run a100-dgeqrf-shape$i $B/tests/testing_dgeqrf $shape -x -g 1 -- --mca device_show_statistics 1
done
# 3. QR timing, old and new interleaved, three shapes, 5 repetitions (no check)
for rep in 1 2 3 4 5; do i=0; for shape in "-M 1940 -N 1300 -K 97 -t 320" "-N 4096 -t 256 -i 32" "-M 8192 -N 4096 -t 256 -i 32"; do i=$((i+1))
  for v in d77c5c9e fix; do
    bin=$R/repro_dgeqrf2; [ $v = d77c5c9e ] && bin=$R/repro_dgeqrf2-d77c5c9e
    run perf-a100-$v-shape$i-r$rep $bin $shape -g 1 -c 16
  done
done; done
# 4. the full DPLASMA suite with the fix
cd $B
timeout -k 30 7200 ctest -L dplasma --timeout 900 --output-on-failure > $L/methane-ctest.log 2>&1
echo "ctest -L dplasma rc=$? $(grep -oE '[0-9]+% tests passed.*' $L/methane-ctest.log) | $(grep -oE 'Total Test time.*' $L/methane-ctest.log) | $(date -u +%T)" >> $S
echo "# end $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $S
