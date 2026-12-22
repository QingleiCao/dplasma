#!/bin/bash
source /home/qcao3/review-pr191.Ug8qSY/env.sh; v=$1; SET=$2; E=/home/qcao3/dplasma/build-jdf-shape/cov-extra.txt; echo "tree,run,rc,good,bad" > $R/logs/extras-$v-$SET.csv
case $SET in
4rd) while read -r l; do n=$(grep -oE 'testing_[a-z0-9_]+' <<< "$l"); run $v 4r-$n "$l"; done < $E;;
4rz) while read -r l; do n=$(grep -oE 'testing_[a-z0-9_]+' <<< "$l"); [ -x $R/b-$v-Release/tests/$n ] && run $v 4r-$n "$l"; done < <(sed -E "s/testing_dsy(ev|but)/testing_zhe\1/; s/testing_dsbrdt/testing_zhbrdt/; s/testing_dor(m)/testing_zun\1/; s/testing_d/testing_z/" $E)
  for t in zherk zher2k zhemm; do run $v 4r-testing_$t "$M 4 @B@/tests/testing_$t -M 287 -N 283 -K 97 -t 19 -P 2 -c 3 -x -v=5"; done;;
loop) for i in $(seq 1 8); do
  run $v rec1-potrf-$i "@B@/tests/testing_dpotrf -N 1600 -t 200 -z 40 -c 8 -x -v=5"
  run $v rec4-potrf-$i "$M 4 @B@/tests/testing_dpotrf -N 1600 -t 200 -z 40 -P 2 -c 4 -x -v=5"
  run $v rec1-geqrf-$i "@B@/tests/testing_dgeqrf -N 1600 -t 200 -z 40 -c 8 -x -v=5"
  run $v dtd4-potrf-$i "$M 4 @B@/tests/testing_dpotrf_dtd -N 1600 -t 80 -P 2 -c 4 -x -v=5"
  run $v dtd4-gemm-$i "$M 4 @B@/tests/testing_dgemm_dtd -M 600 -N 600 -K 600 -t 80 -P 2 -c 4 -x -v=5"
  run $v dtd4-geqrf-$i "$M 4 @B@/tests/testing_dgeqrf_dtd -N 1000 -t 80 -P 2 -c 4 -x -v=5"
  run $v dtd4-getrf-$i "$M 4 @B@/tests/testing_dgetrf_incpiv_dtd -N 1000 -t 80 -i 20 -P 2 -c 4 -x -v=5"
  run $v dtd1-untied-$i "@B@/tests/testing_dpotrf_dtd_untied -N 1600 -t 80 -c 8 -x -v=5"
  run $v heev4-$i "$M 4 @B@/tests/testing_dsyev -N 378 -t 19 -P 2 -c 3 -x -v=5"; done;;
lap) cd $R/b-$v-Release; ninja -t commands tests/testing_dgeadd | tail -2 | sed "s#tests/CMakeFiles/testing_dgeadd.dir/testing_dgeadd.c.o#$R/lap/o-$v.o#g; s#[^ ]*/testing_dgeadd\.c\b#$R/lap/testing_lap.c#g; s#-o tests/testing_dgeadd\b#-I$R/src-$v/tests -o $R/lap/testing_lap-$v#" > $R/lap/build-$v.sh
  bash -e $R/lap/build-$v.sh > $R/logs/lapbuild-$v.log 2>&1 || { echo "lap build $v FAILED" >> $S; exit 1; }
  for g in "2 -N 203 -M 139" "1 -N 203 -M 139" "4 -N 203 -M 139" "2 -N 192 -M 96"; do for op in gen potrf poinv trtri lauum trsm trsmr trmm trmmr syrk syr2k symm gemm getrf_nopiv getrf_1d geqrf ormqr orgqr gelqf ormlq; do
    [ $op = getrf_1d ] && [ "${g%% *}" != 1 ] && continue
    run $v "lap-$op-P$(tr -d ' -' <<< "$g")" "OP=$op $M 4 $R/lap/testing_lap-$v -P $g -t 32 -i 8 -c 2"; done; done;;
esac; echo "extras $v $SET host=$(hostname) done $(date -u +%T)" >> $S
