#!/bin/bash
cd "${BENCH_DIR:?set BENCH_DIR to the benchmark directory}"
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
source <(sed -n '/^busy()/,/^wait_quiet()/p' sweep.sh)
L="-np 4 --map-by ppr:2:package:PE=9 --bind-to core"; G="-P 2 -c 9"
declare -A ARGS=([dsyrk]="-M 20000 -N 20000 -K 20000 -t 320" [dsyr2k]="-M 16000 -N 16000 -K 16000 -t 320" [dsymm]="-M 16000 -N 16000 -K 16000 -t 320")
for k in dsyrk dsyr2k dsymm; do for b in base pr; do
  wait_quiet >/dev/null
  echo "trace $k $b: $(PARSEC_MCA_mca_pins=task_profiler PARSEC_MCA_profile_filename=$PWD/traces/$k-$b timeout -s KILL 600 mpirun $L -x PARSEC_MCA_profile_filename -x PARSEC_MCA_mca_pins prof-$b/tests/testing_$k $G ${ARGS[$k]} -u L 2>&1 | grep gflops)"
  wait_quiet >/dev/null
  echo "rss   $k $b: $(timeout -s KILL 600 mpirun $L python3 -I rss_trace.py $PWD/traces/$k-$b build-$b/tests/testing_$k $G ${ARGS[$k]} -u L 2>&1 | grep gflops)"
done; done
echo COLLECT DONE
