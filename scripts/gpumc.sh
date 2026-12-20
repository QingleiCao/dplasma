#!/bin/bash
#SBATCH -p shared -w methane -N1 -n1 -c 16 --hint=nomultithread --mem=48G --gres=gpu:nvidia:1 -t 01:30:00 -J bump-gpumc
#SBATCH -o /home/qcao3/dplasma/build-parsec-bump/logs/gpumc-%j.out
# The -x checks of the one-GPU configurations on methane: job 81104 passed -x after "--", where the tester ignores it.
source /home/qcao3/dplasma/build-parsec-bump/common.sh
TAG=gpumc; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv; csvhead
echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) cores $(ncores) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)" >> $S
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm
ST="-- --mca device_show_statistics 1"; C="-c 16"
# thread placement of both versions (threads per CPU of a running CPU-only dpotrf), missing from the CPU job
for v in before after; do PARSEC_MCA_device_cuda_enabled=0 $T/cuda-$v/tests/testing_dpotrf -c 16 -g 0 -N 30000 -t 320 > $L/bind-$v.log 2>&1 & p=$!; sleep 6
  echo "bind $v: $(ps -L -o psr= -p $p | sort -n | uniq -c | awk '{printf "%sx cpu%s ", $1, $2}')" >> $S; wait $p; done
ab gpu1 potrf-1g-N40000-nb1000      0 600 "@B@/tests/testing_dpotrf $C -g 1 -N 40000 -t 1000 $ST"
ab gpu1 gemm-1g-N30000-nb1000       0 600 "@B@/tests/testing_dgemm $C -g 1 -M 30000 -N 30000 -K 30000 -t 1000 $ST"
ab gpu1 geqrf-1g-N20000-nb500       0 600 "@B@/tests/testing_dgeqrf $C -g 1 -N 20000 -t 500 $ST"
ab gpu1 potrf_dtd-1g-N30000-nb1000  0 600 "@B@/tests/testing_dpotrf_dtd $C -g 1 -N 30000 -t 1000 $ST"
ab gpu1 potrf-1g-lowmem-N40000      0 900 "PARSEC_MCA_device_cuda_memory_use=10 @B@/tests/testing_dpotrf $C -g 1 -N 40000 -t 1000 $ST"
echo "# end $(date -u +%FT%TZ)" >> $S
