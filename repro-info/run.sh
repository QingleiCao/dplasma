#!/bin/bash
# Runs of the info-array check (ICLDisco/dplasma#188 review, report revision 3), methane's A100, run directly.
#   run.sh unit   unit test, 3 runs each of info_resize (PaRSEC 98debcdef) and info_resize_fixed (with the fix)
#   run.sh qr     repro_keep (PR head 0f19c0f0), REPRO_KEEP=1,0,1,0,1,0: first QR (n 3200, nb 320, ib 32) kept alive
#                 until after the main QR, or destroyed at once; main QR -M 7680 -N 7680 -t 1536 -i 96 -x -g 1 -c 16
#   run.sh potrf  keep_dpotrf_base (master 0fcf0f73), KEEP=1,0,1,0,1,0: a first potrf (n 3200, nb 320) kept alive
#   run.sh gdb    one REPRO_KEEP=1 QR run under gdb, for the backtrace
ulimit -c 0
R=/home/qcao3/dplasma/build-combo/repro-info; L=${LOGDIR:-$R/logs}; mkdir -p $L; cd $R
for v in $(env | grep -oE '^(PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
FIRST="REPRO_FIRST_NB=320 REPRO_FIRST_IB=32 REPRO_FIRST_N=3200 REPRO_RELEASE=1"
MAIN="-M 7680 -N 7680 -t 1536 -i 96 -x -g 1 -c 16"
case "$1" in
  unit)
    for b in info_resize info_resize_fixed; do
      for i in 1 2 3; do ./$b > $L/unit-$b-run$i.log 2>&1; echo "rc=$?" >> $L/unit-$b-run$i.log; done; done ;;
  qr)
    n=0; for k in 1 0 1 0 1 0; do n=$((n+1))
      env REPRO_KEEP=$k $FIRST timeout -k 30 600 ./repro_keep $MAIN > $L/keep$k-run$n.log 2>&1; rc=$?
      echo "KEEP=$k run$n rc=$rc | $(grep -c 'is CORRECT' $L/keep$k-run$n.log) correct, $(grep -c 'suspicious' $L/keep$k-run$n.log) suspicious | $(grep -m1 -iE 'free\(\)|invalid|segmentation|abort|illegal|error' $L/keep$k-run$n.log | cut -c1-100) | $(grep -c 'QR taskpool destroyed' $L/keep$k-run$n.log) destroyed" >> $L/summary.txt; done ;;
  potrf)
    n=0; for k in 1 0 1 0 1 0; do n=$((n+1))
      env KEEP=$k timeout -k 30 300 ./keep_dpotrf_base -N 3200 -t 320 -g 1 -x -c 16 > $L/base-keep$k-run$n.log 2>&1; rc=$?
      echo "master dpotrf KEEP=$k run$n rc=$rc | $(grep -c 'is CORRECT' $L/base-keep$k-run$n.log) correct | $(grep -m1 -iE 'free\(\)|invalid|segmentation|abort|illegal|error' $L/base-keep$k-run$n.log | cut -c1-100) | $(grep -c 'potrf taskpool destroyed' $L/base-keep$k-run$n.log) destroyed" >> $L/summary.txt; done ;;
  gdb)
    env REPRO_KEEP=1 $FIRST UCX_HANDLE_ERRORS=none timeout -k 30 600 gdb -q -batch -ex run -ex bt -ex "frame 0" \
        --args ./repro_keep $MAIN > $L/gdb-keep.log 2>&1 ;;
  *) echo "usage: $0 unit|qr|potrf|gdb"; exit 1 ;;
esac
