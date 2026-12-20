#!/bin/bash
#SBATCH -p shared -N1 -n1 -c 16 --hint=nomultithread --mem=64G -t 00:25:00 -J bump-gpuc
#SBATCH -o /home/qcao3/dplasma/build-parsec-bump/logs/gpuc-%j.out
# dgemm -x on GPUs at a size whose serial reference product finishes (N=10000): 1 GPU, and 2 and 4 when allocated.
# usage: sbatch -w <node> --gres=gpu:nvidia:<n> gpuc.sh <tag>
for j in ${HELD_JOBS//,/ }; do scontrol release $j; done
source /home/qcao3/dplasma/build-parsec-bump/common.sh
TAG=${1:-gpuc}; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv; csvhead
ALLOC=$CUDA_VISIBLE_DEVICES; IFS=, read -r -a G <<< "$ALLOC"; NG=${#G[@]}
echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) cores $(ncores) CUDA_VISIBLE_DEVICES=$ALLOC" >> $S
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm
ST="-- --mca device_show_statistics 1"; C="-c 16"
for g in 1 2 4; do [ $NG -ge $g ] || continue
  export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${G[*]:0:$g}")
  ab gpu$g gemm-${g}g-N10000-check 0 600 "@B@/tests/testing_dgemm $C -g $g -M 10000 -N 10000 -K 10000 -t 1000 $ST"
done
echo "# end $(date -u +%FT%TZ)" >> $S
