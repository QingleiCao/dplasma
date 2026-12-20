#!/bin/bash
#SBATCH -p shared -w guyot -N1 -n1 -c 32 --hint=nomultithread --mem=300G --gres=gpu:nvidia:4 -t 03:30:00 -J shape-gpu
#SBATCH -o /home/qcao3/dplasma/build-jdf-shape/logs/gpu-%j.out
# GPU stage. Default node guyot (2x EPYC 7742, A100-SXM4-80GB, full NVLink mesh); also run on methane's single A100-PCIE-40GB with
#   sbatch -w methane --gres=gpu:nvidia:1 -c 16 --mem=48G gpu.sh gpu-methane
# In short: GPU ctest for both versions, then interleaved A/B timings on 1, 2 and 4 GPUs.
source /home/qcao3/dplasma/build-jdf-shape/common.sh
TAG=${1:-gpu}; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv; csvhead
NC=$(ncores); ALLOC=$CUDA_VISIBLE_DEVICES; IFS=, read -r -a G <<< "$ALLOC"
{ echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) cores $NC ($(grep Cpus_allowed_list /proc/self/status | cut -f2)) CUDA_VISIBLE_DEVICES=$ALLOC"
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader; } >> $S
[ ${#G[@]} -ge 1 ] || { echo "no GPU allocated, stop" >> $S; exit 1; }
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
NG=${#G[@]}; G1=${G[0]}; G2=$G1; [ $NG -ge 2 ] && G2=${G[0]},${G[1]}; G4=$ALLOC
ST="-- --mca device_show_statistics 1"
# 1. correctness: every GPU test of the build (DPLASMA 1gpu/2gpu/lowmem/dtd and PaRSEC's own cuda tests), two devices visible
export CUDA_VISIBLE_DEVICES=$G2
for v in before after; do runctest $v gpu -R "cuda|gpu"; done
# 2. one GPU
R=${REPS:-5}; C="-c 16"
export CUDA_VISIBLE_DEVICES=$G1
ab gpu1 potrf-1g-N40000-nb1000      $R 600 "@B@/tests/testing_dpotrf $C -g 1 -N 40000 -t 1000 $ST"
NOCHECK=1 ab gpu1 gemm-1g-N30000-nb1000       $R 600 "@B@/tests/testing_dgemm $C -g 1 -M 30000 -N 30000 -K 30000 -t 1000 $ST"
ab gpu1 geqrf-1g-N20000-nb500       $R 600 "@B@/tests/testing_dgeqrf $C -g 1 -N 20000 -t 500 $ST"
ab gpu1 potrf_dtd-1g-N30000-nb1000  $R 600 "@B@/tests/testing_dpotrf_dtd $C -g 1 -N 30000 -t 1000 $ST"
ab gpu1 potrf-1g-lowmem-N40000      $R 900 "PARSEC_MCA_device_cuda_memory_use=10 @B@/tests/testing_dpotrf $C -g 1 -N 40000 -t 1000 $ST"
# 3. two GPUs
R=${REPS_MG:-3}
if [ $NG -ge 2 ]; then
export CUDA_VISIBLE_DEVICES=$G2
ab gpu2 potrf-2g-N60000-nb1000      $R 900 "@B@/tests/testing_dpotrf $C -g 2 -N 60000 -t 1000 $ST"
NOCHECK=1 ab gpu2 gemm-2g-N40000-nb1000       $R 900 "@B@/tests/testing_dgemm $C -g 2 -M 40000 -N 40000 -K 40000 -t 1000 $ST"
ab gpu2 potrf_dtd-2g-N40000-nb1000  $R 900 "@B@/tests/testing_dpotrf_dtd $C -g 2 -N 40000 -t 1000 $ST"
ab gpu2 potrf-2g-lowmem-N60000      $R 900 "PARSEC_MCA_device_cuda_memory_use=10 @B@/tests/testing_dpotrf $C -g 2 -N 60000 -t 1000 $ST"
fi
# 4. all allocated GPUs (4): timings without the check at full size, the check at a smaller size
if [ $NG -ge 4 ]; then
export CUDA_VISIBLE_DEVICES=$G4
NOCHECK=1 ab gpu4 potrf-4g-N80000-nb1000     $R 900 "@B@/tests/testing_dpotrf $C -g $NG -N 80000 -t 1000 $ST"
NOCHECK=1 ab gpu4 gemm-4g-N50000-nb1000      $R 900 "@B@/tests/testing_dgemm $C -g $NG -M 50000 -N 50000 -K 50000 -t 1000 $ST"
NOCHECK=1 ab gpu4 potrf_dtd-4g-N60000-nb1000 $R 900 "@B@/tests/testing_dpotrf_dtd $C -g $NG -N 60000 -t 1000 $ST"
ab gpu4 potrf-4g-N40000-check     0 900 "@B@/tests/testing_dpotrf $C -g $NG -N 40000 -t 1000 $ST"
for g in 1 2 4; do [ $NG -ge $g ] || continue; export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${G[*]:0:$g}")
  ab gpu$g gemm-${g}g-N10000-check 0 600 "@B@/tests/testing_dgemm $C -g $g -M 10000 -N 10000 -K 10000 -t 1000 $ST"; done; export CUDA_VISIBLE_DEVICES=$G4
ab gpu4 potrf_dtd-4g-N40000-check 0 900 "@B@/tests/testing_dpotrf_dtd $C -g $NG -N 40000 -t 1000 $ST"
ab gpu4 geqrf-4g-N20000-check     0 900 "@B@/tests/testing_dgeqrf $C -g $NG -N 20000 -t 500 $ST"
fi
echo "# end $(date -u +%FT%TZ)" >> $S
