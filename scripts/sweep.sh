#!/bin/bash
# A/B sweep: base (upstream master 025f3a36) vs pr (+5 look-ahead commits), methane 2x18 cores
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
cd "${BENCH_DIR:?set BENCH_DIR to the benchmark directory}"
OUT=${OUT:-results.csv}; REPS=${REPS:-5}; CONFIGS=${CONFIGS:-"1 4 8"}
[ -f $OUT ] || echo "nproc,kernel,uplo,build,rep,time_s,gflops,maxrss_max_kb,maxrss_sum_kb,busy_before,busy_after,ok" > $OUT
# kernel : size args
declare -A ARGS=(
  [dsyrk]="-M 20000 -N 20000 -K 20000 -t 320"
  [dsyr2k]="-M 16000 -N 16000 -K 16000 -t 320"
  [dsymm]="-M 16000 -N 16000 -K 16000 -t 320"
  [zherk]="-M 12000 -N 12000 -K 12000 -t 256"
  [zher2k]="-M 10000 -N 10000 -K 10000 -t 256"
  [zhemm]="-M 10000 -N 10000 -K 10000 -t 256"
)
busy() { read -r _ a b c d e f g h _ < /proc/stat; t1=$((a+b+c+d+e+f+g+h)); i1=$((d+e)); sleep 3
  read -r _ a b c d e f g h _ < /proc/stat; t2=$((a+b+c+d+e+f+g+h)); i2=$((d+e)); awk -v i=$((i2-i1)) -v t=$((t2-t1)) 'BEGIN{printf "%.3f", 1-i/t}'; }
wait_quiet() { while :; do x=$(busy); if awk -v x=$x 'BEGIN{exit !(x<0.04)}'; then echo $x; return; fi; echo "$(date +%T) busy=$x waiting" >> sweep.log; sleep 30; done; }
for np in $CONFIGS; do
  case $np in
    1) L="-np 1 --bind-to none"; G="-P 1 -c 36";;
    4) L="-np 4 --map-by ppr:2:package:PE=9 --bind-to core"; G="-P 2 -c 9";;
    8) L="-np 8 --map-by ppr:4:package:PE=4 --bind-to core"; G="-P 2 -c 4";;
  esac
  for rep in $(seq 1 $REPS); do
    for k in dsyrk dsyr2k dsymm zherk zher2k zhemm; do
      for u in L U; do
        if (( rep % 2 )); then order="base pr"; else order="pr base"; fi
        for b in $order; do
          load=$(wait_quiet)
          o=$(timeout -s KILL 600 mpirun $L python3 -I rss.py build-$b/tests/testing_$k $G ${ARGS[$k]} -u $u 2>&1)
          t=$(echo "$o" | awk '/TIME\(s\)/{print $3}'); g=$(echo "$o" | awk '/gflops/{print $(NF-1)}')
          mx=$(echo "$o" | awk '/maxrss_kb/{if($3>m)m=$3}END{print m+0}'); sm=$(echo "$o" | awk '/maxrss_kb/{s+=$3}END{print s+0}')
          ok=1; echo "$o" | grep -qiE "oneMKL ERROR|error|abort|signal" && ok=0
          after=$(busy); echo "$np,$k,$u,$b,$rep,$t,$g,$mx,$sm,$load,$after,$ok" >> $OUT
        done
      done
    done
  done
done
echo SWEEP DONE
