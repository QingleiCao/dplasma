#!/bin/bash
# cpu.sh <a|b|c>: one node, no GPU
TAG=cpu-$1; source /home/qcao3/review-pr191.Ug8qSY/r6/common.sh; J=$SLURM_JOB_ID; NC=$(ncores); start; one_node; export PARSEC_MCA_device_cuda_enabled=0; n=${REPS:-8}
case $1 in
a) ab potrf-N14000-nb320 $n 120 "@B@/testing_dpotrf -c $NC -g 0 -N 14000 -t 320"; ab gemm-N7000-nb320 $n 120 "@B@/testing_dgemm -c $NC -g 0 -M 7000 -N 7000 -K 7000 -t 320"
   ab potrf_dtd-N12000-nb320 $n 120 "@B@/testing_dpotrf_dtd -c $NC -g 0 -N 12000 -t 320";;
b) ab geqrf-N9000-nb320 $n 120 "@B@/testing_dgeqrf -c $NC -g 0 -N 9000 -t 320"; ab getrf_nopiv-N12000-nb320 $n 120 "@B@/testing_dgetrf_nopiv -c $NC -g 0 -N 12000 -t 320"
   ab zpotrf-N8000-nb320 $n 120 "@B@/testing_zpotrf -c $NC -g 0 -N 8000 -t 320";;
c|d) ab gemm-N4000-nb40 $n 120 "@B@/testing_dgemm -c $NC -g 0 -M 4000 -N 4000 -K 4000 -t 40"; ab potrf-N8000-nb48 $n 120 "@B@/testing_dpotrf -c $NC -g 0 -N 8000 -t 48"
   ab gemm-N4800-nb80 $n 120 "@B@/testing_dgemm -c $NC -g 0 -M 4800 -N 4800 -K 4800 -t 80"
   if which perf >/dev/null 2>&1; then for r in 1 2 3; do for v in base head; do perf stat -x, -e instructions:u -o $O/instr-$v-r$r.stat $R/b-$v-Release/tests/testing_dgemm -c $NC -g 0 -M 4000 -N 4000 -K 4000 -t 40 > /dev/null 2>&1 < /dev/null; echo "instr gemm-N4000-nb40 $v $r $(grep instructions $O/instr-$v-r$r.stat | cut -d, -f1)" >> $S; done; done; fi;;
esac; fin
