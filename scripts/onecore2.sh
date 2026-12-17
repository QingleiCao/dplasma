#!/bin/bash
# getrf with four threads bound to core 0 (the new ctests' command), 10 runs per test and version, one log per run.
# Run on methane after the full suites (reruns step 3 of methane.sh, whose single-precision logs overwrote each other).
ulimit -c 0
T=/home/qcao3/dplasma/build-combo; L=$T/logs/onecore2; S=$T/logs/onecore2-summary.txt; mkdir -p $L
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
echo "# host $(hostname) start $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" > $S
for v in before after; do for p in s d; do for a in 1d qrf; do
  n=testing_${p}getrf_$a; c=0; s=0; o=0
  for i in $(seq 1 10); do
    timeout -k 10 120 $T/cuda-$v/tests/$n -N 20 -t 2 -c 4 -x -v=5 -- --mca bind_map 0,0,0,0 > $L/$v-$n-$i.log 2>&1; r=$?
    if [ $r -eq 0 ] && grep -q -E "Solution (with b )?is CORRECT" $L/$v-$n-$i.log; then c=$((c+1)); elif grep -q -i "suspicious" $L/$v-$n-$i.log; then s=$((s+1)); else o=$((o+1)); fi
  done
  echo "onecore $v $n: correct $c / suspicious $s / other $o of 10" >> $S
done; done; done
echo "# end $(date -u +%FT%TZ)" >> $S
