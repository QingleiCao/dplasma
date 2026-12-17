#!/bin/bash
# methane (A100): does master's single-precision POTRF write past its undersized cuSOLVER workspace?
# The workspace is a cudaMalloc of its own (gpu_device->memory_allocate), so memcheck knows its bounds.
ulimit -c 0
T=/home/qcao3/dplasma/build-combo; L=$T/logs; S=$L/sanitize-summary.txt
CS=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/cuda-12.6.2-bgp6v4qsxic23yb6tryztyjtblds2x6r/bin/compute-sanitizer
for v in $(env | grep -oE '^(PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
echo "# host $(hostname) $(nvidia-smi -L | head -1) start $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg) $($CS --version | tail -1)" > $S
for p in s d; do for v in before after; do
  n=sanitize-$v-${p}potrf
  t0=$(date +%s); timeout -k 30 1200 $CS --tool memcheck --leak-check no --print-limit 50 \
     $T/cuda-$v/tests/testing_${p}potrf -N 960 -t 320 -g 1 -x -- --mca device_show_statistics 1 > $L/$n.log 2>&1; rc=$?
  echo "$n rc=$rc $(( $(date +%s)-t0 ))s | $(grep -m1 -E 'ERROR SUMMARY' $L/$n.log) | invalid-accesses $(grep -c -E 'Invalid __global__ (write|read)' $L/$n.log) | $(grep -c 'Factorization is CORRECT' $L/$n.log) fact-correct | declines $(grep -c 'falling back to another incarnation' $L/$n.log)" >> $S
done; done
echo "# end $(date -u +%FT%TZ)" >> $S
