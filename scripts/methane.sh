#!/bin/bash
# methane (A100-PCIE-40GB), run directly. before = ICLDisco master 0fcf0f73, after = the combined branch;
# both with PaRSEC 98debcdef (master's pin). Order: short reproducers first, then the full suites.
ulimit -c 0
T=/home/qcao3/dplasma/build-combo; L=$T/logs; S=$L/methane-summary.txt
for v in $(env | grep -oE '^(PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
echo "# host $(hostname) $(nvidia-smi -L | head -1) start $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" > $S
run() { local n=$1; shift; local t0=$(date +%s.%N); timeout -k 30 600 "$@" > $L/$n.log 2>&1; local rc=$?
  echo "$n rc=$rc $(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1fs", b-a}') | $(grep -m1 -oE '[0-9.]+ gflops' $L/$n.log) | $(grep -E -c 'CORRECT|correct' $L/$n.log) correct-lines, $(grep -E -c 'SUSPICIOUS|suspicious|INCORRECT|incorrect' $L/$n.log) bad-lines | $(grep -m1 -iE 'segmentation|signal|abort|workspaces' $L/$n.log | cut -c1-90)" >> $S; }
# 1. #1: NULL register hooks (test-only tester patch, not in the PR)
for v in before after; do for hooks in set null; do for i in 1 2 3; do
  E=(); [ $hooks = null ] && E=(env DPLASMA_TEST_NULL_REGISTER_HOOKS=1)
  run nullhooks-$v-$hooks-$i "${E[@]}" $T/cuda-$v-null/tests/testing_dpotrf -N 3200 -t 320 -g 1 -x -- --mca device_show_statistics 1
done; done; done
# 2. #5: geqrf on the A100, the three shapes of the fork PR
for v in before after; do i=0; for shape in "-M 1940 -N 1300 -K 97 -t 320" "-N 4096 -t 256 -i 32" "-M 8192 -N 4096 -t 256 -i 32"; do i=$((i+1))
  run geqrf-a100-$v-shape$i $T/cuda-$v/tests/testing_dgeqrf $shape -x -g 1 -- --mca device_show_statistics 1
done; done
# 3. #11: the new one-core getrf tests, 10 runs each, with the command ctest uses (before: same command, before's binaries)
cd $T/cuda-after; mapfile -t CMDS < <(ctest -N -V -R onecore | sed -n 's/^.*Test command: //p')
for v in before after; do for c in "${CMDS[@]}"; do n=$(echo "$c" | grep -oE 'testing_dgetrf_[a-z0-9]+'); ok=0; bad=0
  for i in $(seq 1 10); do cc=${c//cuda-after/cuda-$v}; timeout -k 10 120 bash -c "$cc" > $L/onecore-$v-$n-$i.log 2>&1 && ok=$((ok+1)) || bad=$((bad+1)); done
  echo "onecore $v $n: pass $ok / fail $bad of 10 | cmd: ${c//cuda-after/cuda-$v}" >> $S
done; done
# 4. Full DPLASMA suite, before then after
for v in before after; do
  cd $T/cuda-$v
  timeout -k 30 7200 ctest -L dplasma --timeout 900 --output-on-failure > $L/methane-$v-ctest.log 2>&1
  echo "$v ctest -L dplasma rc=$? $(grep -oE '[0-9]+% tests passed.*' $L/methane-$v-ctest.log) | $(grep -oE 'Total Test time.*' $L/methane-$v-ctest.log) | $(date -u +%T)" >> $S
done
echo "# end $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $S
