#!/bin/bash
#SBATCH -p shared -w methane -N1 -n1 -c 32 --hint=nomultithread --mem=64G -t 02:00:00 -J fix-cpu
#SBATCH -o /home/qcao3/dplasma/build-fix/logs/cpusuite-%j.out
# Non-GPU ctest suite (-LE gpu) of the three fix builds on methane, as build-parsec-bump/cpu.sh runs it.
source /home/qcao3/dplasma/build-fix/common.sh
TAG=cpusuite; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt
echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) cores $(ncores)" >> $S
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
export PARSEC_MCA_device_cuda_enabled=0
for v in ${VERS:-dtd poll reg}; do runctest $v cpu -LE gpu; done
echo "# end $(date -u +%FT%TZ)" >> $S
