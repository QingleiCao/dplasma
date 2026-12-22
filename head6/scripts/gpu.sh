#!/bin/bash
# gpu.sh <1|2>: timings and -x checks on one or two V100
TAG=gpu$1; source /home/qcao3/review-pr191.Ug8qSY/r6/common.sh; start; one_node; nvidia-smi --query-gpu=index,name,utilization.gpu --format=csv,noheader >> $S; n=${REPS:-8}
G1=${CUDA_VISIBLE_DEVICES%%,*}; ALL=$CUDA_VISIBLE_DEVICES; NG=$(tr ',' '\n' <<< $ALL | wc -l); echo "devices $ALL" >> $S
if [ $1 = 1 ]; then
ab potrf-1g-N30000-nb1000 $n 200 "@B@/testing_dpotrf -c 8 -g 1 -N 30000 -t 1000"; ab gemm-1g-N20000-nb1000 $n 200 "@B@/testing_dgemm -c 8 -g 1 -M 20000 -N 20000 -K 20000 -t 1000"
ab geqrf-1g-N16000-nb500 $n 200 "@B@/testing_dgeqrf -c 8 -g 1 -N 16000 -t 500"
for k in potrf geqrf potrf_dtd posv; do chk $k-1g-N10000-nb500 200 "@B@/testing_d$k -c 8 -g 1 -N 10000 -t 500 -x"; done
else
ab potrf-2g-N40000-nb1000 $n 200 "@B@/testing_dpotrf -c 8 -g 2 -N 40000 -t 1000"; ab gemm-2g-N28000-nb1000 $n 200 "@B@/testing_dgemm -c 8 -g 2 -M 28000 -N 28000 -K 28000 -t 1000"
ab potrf_dtd-2g-N24000-nb1000 $n 200 "@B@/testing_dpotrf_dtd -c 8 -g 2 -N 24000 -t 1000"
for k in potrf potrf_dtd; do chk $k-2g-N10000-nb500 200 "@B@/testing_d$k -c 8 -g 2 -N 10000 -t 500 -x"; done
fi; fin
