#!/bin/bash
# Reproducer runs for the ICLDisco/dplasma#188 review: two GPU QRs of different tile sizes in one process.
# Binary: repro_dgeqrf2 (PR head d77c5c9e, PaRSEC 98debcdef), methane A100, run directly.
ulimit -c 0
R=/home/qcao3/dplasma/build-combo/repro-wsize; L=${LOGDIR:-$R/logs}; S=$L/summary.txt; BIN=${BIN:-$R/repro_dgeqrf2}; mkdir -p $L
for v in $(env | grep -oE '^(PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
MAIN="-M 7680 -N 7680 -t 1536 -i 96 -x -g 1 -c 16"
run() { local n=$1; shift; local t0=$(date +%s.%N)
  env "$@" timeout -k 30 600 $BIN $MAIN -- --mca device_show_statistics 1 > $L/$n.log 2>&1; local rc=$?
  echo "$n rc=$rc $(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1fs", b-a}') | env: $* | $(grep -c 'is CORRECT' $L/$n.log) correct, $(grep -c 'suspicious' $L/$n.log) suspicious | $(grep -m1 'REPRO result' $L/$n.log) | $(grep -m1 -iE 'segmentation|signal|abort|illegal|error' $L/$n.log | cut -c1-100)" >> $S; }
case "$1" in
  sanity) run sanity-alone REPRO_RELEASE=1 ;;
  all)
    echo "# host $(hostname) $(nvidia-smi -L | head -1) start $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg) | main: $MAIN" >> $S
    for i in 1 2 3; do
      run A-alone-$i                REPRO_RELEASE=1
      run B-small-first-norelease-$i REPRO_FIRST_NB=320 REPRO_FIRST_IB=32 REPRO_FIRST_N=3200 REPRO_RELEASE=0
      run C-small-first-release-$i   REPRO_FIRST_NB=320 REPRO_FIRST_IB=32 REPRO_FIRST_N=3200 REPRO_RELEASE=1
      run D-same-first-norelease-$i  REPRO_FIRST_NB=1536 REPRO_FIRST_IB=96 REPRO_FIRST_N=4608 REPRO_RELEASE=0
    done
    echo "# end $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $S ;;
esac
