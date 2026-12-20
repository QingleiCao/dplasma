#!/bin/bash
#SBATCH -p shared -w methane -N1 -n1 -c 32 --hint=nomultithread --mem=64G -t 05:00:00 -J bump-cpu
#SBATCH -o /home/qcao3/dplasma/build-parsec-bump/logs/cpu-%j.out
# CPU stage on methane (2x18-core Xeon Gold 6140): non-GPU ctest for both versions, then interleaved A/B timings.
source /home/qcao3/dplasma/build-parsec-bump/common.sh
L=$T/logs/cpu; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/cpu.csv; csvhead
NC=$(ncores)
{ echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) physical cores in cpuset: $NC ($(grep Cpus_allowed_list /proc/self/status | cut -f2)) load $(cut -d' ' -f1-3 /proc/loadavg)"; } >> $S
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
export PARSEC_MCA_device_cuda_enabled=0
# 0. thread placement of both versions (threads per CPU of a running dpotrf)
for v in before after; do $T/cuda-$v/tests/testing_dpotrf -c $NC -g 0 -N 16000 -t 320 > $L/bind-$v.log 2>&1 & p=$!; sleep 4
  echo "bind $v: $(ps -L -o psr= -p $p | sort -n | uniq -c | awk '{printf "%s@cpu%s ", $1, $2}')" >> $S; wait $p; done
# 1. correctness: every non-GPU test (DPLASMA and PaRSEC's own)
for v in before after; do runctest $v cpu -LE gpu; done
# 2. timings, 5 repetitions, interleaved
R=${REPS:-5}; M4="mpiexec -np 4 --map-by slot:PE=8 --bind-to core"
ab cpu potrf-N30000-nb320        $R 600 "@B@/tests/testing_dpotrf -c $NC -g 0 -N 30000 -t 320"
ab cpu potrf-N20000-nb120        $R 600 "@B@/tests/testing_dpotrf -c $NC -g 0 -N 20000 -t 120"
ab cpu geqrf-N20000-nb320        $R 600 "@B@/tests/testing_dgeqrf -c $NC -g 0 -N 20000 -t 320"
ab cpu getrf_nopiv-N24000-nb320  $R 600 "@B@/tests/testing_dgetrf_nopiv -c $NC -g 0 -N 24000 -t 320"
ab cpu gemm-N16000-nb320         $R 600 "@B@/tests/testing_dgemm -c $NC -g 0 -M 16000 -N 16000 -K 16000 -t 320"
ab cpu potrf_dtd-N20000-nb320    $R 600 "@B@/tests/testing_dpotrf_dtd -c $NC -g 0 -N 20000 -t 320"
ab cpu4r potrf-4r-N30000-nb320     $R 600 "$M4 @B@/tests/testing_dpotrf -P 2 -c 8 -g 0 -N 30000 -t 320"
ab cpu4r geqrf-4r-N20000-nb320     $R 600 "$M4 @B@/tests/testing_dgeqrf -P 2 -c 8 -g 0 -N 20000 -t 320"
ab cpu4r gemm-4r-N16000-nb320      $R 600 "$M4 @B@/tests/testing_dgemm -P 2 -c 8 -g 0 -M 16000 -N 16000 -K 16000 -t 320"
ab cpu4r potrf_dtd-4r-N16000-nb320 $R 600 "$M4 @B@/tests/testing_dpotrf_dtd -P 2 -c 8 -g 0 -N 16000 -t 320"
echo "# end $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $S
