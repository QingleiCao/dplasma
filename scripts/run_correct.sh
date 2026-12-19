#!/bin/bash
# usage: run_correct.sh <build names...>  -> LU / view / GER reproducers, 3 runs each
T=/home/qcao3/dplasma/build-pr178
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH MKL_NUM_THREADS=1
ulimit -c 0
one() { # label cmd...
  local lab=$1; shift
  o=$(timeout -k 5 -s KILL 120 "$@" 2>&1); rc=$?
  res=$(echo "$o" | grep -E "^(GETRF_1D|LASWP|GETRF_INCPIV|GER|VIEW|OUTSIDE)|wrong|rel\.diff|outside" | tr '\n' '|')
  err=$(echo "$o" | grep -m1 -E "double free|Segmentation|signal 11|corrupt|Abort|illegal|Illegal" | cut -c1-70)
  echo "$lab exit=$rc | $res $err"
}
for b in "$@"; do
  for N in 380 378; do for r in 1 2 3; do one "lu $b N=$N r=$r" $T/bin/lu_$b -N $N -t 19 -i 7 -c 4; done; done
  for V in 380 378; do for r in 1 2 3; do one "view $b V=$V r=$r" $T/bin/lu_view_$b -N $V -t 19 -i 7 -c 4; done; done
  for s in "256 256 32 64" "250 250 32 64" "256 256 64 64" "256 256 64 32"; do set -- $s
    for r in 1 2 3; do one "ger $b M=$1 N=$2 MB=$3 NB=$4 r=$r" $T/bin/ger_$b -M $1 -N $2 -t $3 -T $4 -c 4; done; done
done
