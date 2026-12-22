#!/bin/bash
# mn.sh <a|b>: two nodes over 1 GbE, 2 ranks per node, 4 cores per rank
TAG=mn-$1; source /home/qcao3/review-pr191.Ug8qSY/r6/common.sh; start; export PARSEC_MCA_device_cuda_enabled=0
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm,tcp OMPI_MCA_btl_tcp_if_include=10.0.0.0/24; M="mpiexec --map-by ppr:2:node:PE=4 --bind-to core"; n=${REPS:-8}
$M hostname >> $S 2>&1
ab potrf-4r-N10000-nb320 $n 120 "$M @B@/testing_dpotrf -P 2 -c 4 -g 0 -N 10000 -t 320"; ab gemm-4r-N7000-nb320 $n 120 "$M @B@/testing_dgemm -P 2 -c 4 -g 0 -M 7000 -N 7000 -K 7000 -t 320"
ab geqrf-4r-N8000-nb320 $n 120 "$M @B@/testing_dgeqrf -P 2 -c 4 -g 0 -N 8000 -t 320"; ab potrf_dtd-4r-N8000-nb320 $n 120 "$M @B@/testing_dpotrf_dtd -P 2 -c 4 -g 0 -N 8000 -t 320"
for k in potrf geqrf potrf_dtd; do chk $k-4r-N4000-nb320 200 "$M @B@/testing_d$k -P 2 -c 4 -g 0 -N 4000 -t 320 -x"; done; fin
