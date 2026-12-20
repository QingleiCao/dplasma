#!/bin/bash
#SBATCH -p shared -N2 --ntasks-per-node=2 -c 8 --mem=40G -t 04:00:00 -J bump-mn
#SBATCH -o /home/qcao3/dplasma/build-parsec-bump/logs/mn-%j.out
# Multi-node stage: 2 nodes over 1 GbE TCP (ob1/tcp on 10.0.0.0/24), 8 physical cores per node. usage: sbatch -w nodeA,nodeB mn.sh <tag>
source /home/qcao3/dplasma/build-parsec-bump/common.sh
TAG=${1:-mn}; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv; csvhead
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm,tcp OMPI_MCA_btl_tcp_if_include=${TCPNET:-10.0.0.0/24}
echo "# job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST start $(date -u +%FT%TZ) tcp net $OMPI_MCA_btl_tcp_if_include" >> $S
R2="mpiexec --map-by ppr:1:node:PE=8 --bind-to core"; R4="mpiexec --map-by ppr:2:node:PE=4 --bind-to core"
$R4 --report-bindings hostname >> $S 2>&1
R=${REPS:-3}
ab mn2 potrf-2r-N12000-nb320        $R 900 "$R2 @B@/tests/testing_dpotrf -P 1 -c 8 -g 0 -N 12000 -t 320"
ab mn4 potrf-4r-N12000-nb320        $R 900 "$R4 @B@/tests/testing_dpotrf -P 2 -c 4 -g 0 -N 12000 -t 320"
ab mn4 geqrf-4r-N10000-nb320        $R 900 "$R4 @B@/tests/testing_dgeqrf -P 2 -c 4 -g 0 -N 10000 -t 320"
ab mn4 gemm-4r-N10000-nb320         $R 900 "$R4 @B@/tests/testing_dgemm -P 2 -c 4 -g 0 -M 10000 -N 10000 -K 10000 -t 320"
ab mn4 getrf_1d-4r-N8000-nb320      $R 900 "$R4 @B@/tests/testing_dgetrf_1d -P 1 -c 4 -g 0 -N 8000 -t 320"
ab mn4 potrf_dtd-4r-N10000-nb320    $R 900 "$R4 @B@/tests/testing_dpotrf_dtd -P 2 -c 4 -g 0 -N 10000 -t 320"
ab mn4 potrf_dtd_untied-4r-N10000   $R 900 "$R4 @B@/tests/testing_dpotrf_dtd_untied -P 2 -c 4 -g 0 -N 10000 -t 320"
ab mn4 gemm_dtd-4r-N8000-nb320      $R 900 "$R4 @B@/tests/testing_dgemm_dtd -P 2 -c 4 -g 0 -M 8000 -N 8000 -K 8000 -t 320"
ab mn4 geqrf_dtd-4r-N8000-nb320     $R 900 "$R4 @B@/tests/testing_dgeqrf_dtd -P 2 -c 4 -g 0 -N 8000 -t 320"
echo "# end $(date -u +%FT%TZ)" >> $S
