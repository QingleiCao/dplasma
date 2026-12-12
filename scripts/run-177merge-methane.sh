#!/bin/bash
# Methane (1x A100, host of the CI NVIDIA runner): the tree CI tests for #177, i.e. the PR merged into
# master 025f3a36 (merge tree fe1a955d, PaRSEC 98debcdef), against master 025f3a36 itself.
# Direct runs use the same mpiexec line and environment as ctest; "-x" adds the numerical check,
# which also runs the transposed products (SUMMA).
T=/home/qcao3/dplasma/build-pr175; R=$T/results/177merge-methane; mkdir -p $R
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
export PARSEC_MCA_device_cuda_enabled=0 PARSEC_MCA_device_hip_enabled=0 PARSEC_MCA_device_level_zero_enabled=0
export PARSEC_MCA_device_cuda_memory_use=10 PARSEC_MCA_device_hip_memory_use=10 PARSEC_MCA_device_level_zero_memory_use=10
MPIEXEC=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/openmpi-5.0.5-24tp3ez2epnadfl3x57bpvg5epgjshqh/bin/mpiexec
ulimit -c 0
run() { local name=$1 b=$2; shift 2
  (cd $T/cuda-$b/tests && timeout -s KILL 600 $MPIEXEC -n 4 ./testing_dgemm "$@" > $R/$name.log 2>&1); local rc=$?
  echo "-- $name rc=$rc: $(grep -E 'TESTING DGEMM.*(PASSED|FAILED)' $R/$name.log | sed -E 's/ *-+ TESTING DGEMM //; s/\.+ //' | tr '\n' ' ') $(grep -m1 -oE 'Caught signal [0-9]+ \([^)]*\)|Assertion .*failed' $R/$name.log)"; }
LOW=(-- --mca device_cuda_memory_number_of_blocks 21)
for b in mastercur 177merge; do
  echo "=== $(date +%T) $b"
  run $b-lowmem-x $b -N 1940 -t 320 -x -v=5 -g 2 -P 2 "${LOW[@]}"
  run $b-wide-x   $b -M 960 -N 19200 -K 960 -t 320 -x -v=5 -g 2 -P 2 "${LOW[@]}"
  run $b-tall-x   $b -M 19200 -N 960 -K 960 -t 320 -x -v=5 -g 2 -P 2 "${LOW[@]}"
done
echo "=== $(date +%T) 177merge ctest -L gpu (lowmem included)"
(cd $T/cuda-177merge && ctest -L gpu --timeout 600 --output-on-failure > $R/ctest-gpu-177merge.log 2>&1)
grep -E "tests passed|tests failed|\(Failed\)|\(Timeout\)" $R/ctest-gpu-177merge.log
echo "=== $(date +%T) mastercur ctest -L gpu"
(cd $T/cuda-mastercur && ctest -L gpu --timeout 600 --output-on-failure > $R/ctest-gpu-mastercur.log 2>&1)
grep -E "tests passed|tests failed|\(Failed\)|\(Timeout\)" $R/ctest-gpu-mastercur.log
echo "=== $(date +%T) done"
