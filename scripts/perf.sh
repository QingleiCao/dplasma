#!/bin/bash
# LAPACK-storage dgemm / dpotrf, one process, 32 threads: time and extra memory around the dgemm call.
# usage: perf.sh <reps> <builds...>   alternating order; N=8000 (partial last tiles) and N=8192 (none), NB=256
T=/home/qcao3/dplasma/build-pr178
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH MKL_NUM_THREADS=1
reps=$1; shift
out=$T/logs/${PERF_OUT:-perf.tsv}; echo -e "rep\tbuild\tN\tdgemm_s\tdpotrf_s\tdgemm_extra_kB\toperands_kB\tcheck\tload1" > $out
for rep in $(seq 1 $reps); do for N in 8000 8192; do for b in "$@"; do
  o=$(timeout -k 10 -s KILL 600 $T/bin/lapack_mem_$b -N $N -t 256 -c 32 2>&1)
  g=$(echo "$o" | awk '/^TIME lapack-storage dgemm/{print $4}'); p=$(echo "$o" | awk '/^TIME lapack-storage dpotrf/{print $4}')
  m=$(echo "$o" | sed -n 's/^MEM.*extra \([0-9]*\) kB (operands \([0-9]*\) kB).*/\1\t\2/p')
  c=$(echo "$o" | grep -E "^(GEMM|POTRF)" | grep -o -- "-> [A-Z]*" | tr -d '> -' | tr '\n' ',')
  echo -e "$rep\t$b\t$N\t$g\t$p\t$m\t$c\t$(cut -d' ' -f1 /proc/loadavg)" >> $out
done; done; done
echo perf done
