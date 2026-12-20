#!/bin/bash
#SBATCH -p shared -w serotonin -N1 -n1 -c 14 --mem=20G -t 01:00:00 -J bump-flake
#SBATCH -o /home/qcao3/dplasma/build-parsec-bump/logs/flake-%j.out
# Failure rate of dplasma_dgetrf_1d_mpi (issue #18, intermittent on master) on both versions, Debug and Release, ctest's own command, interleaved.
source /home/qcao3/dplasma/build-parsec-bump/common.sh
L=$T/logs/flake; mkdir -p $L; S=$L/summary.txt; N=${RUNS:-60}
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe PARSEC_MCA_device_cuda_enabled=0
echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) runs $N per build" >> $S
declare -A FAIL
for i in $(seq 1 $N); do for b in before-debug after-debug before after; do d=$T/cuda-$b; [ $b = before ] || [ $b = after ] || d=$T/cuda-$b
  ( cd $d/tests && timeout -s KILL 120 mpiexec --bind-to none --oversubscribe -n 4 ./testing_dgetrf_1d -N 378 -t 19 -P 1 -x -v=5 > $L/getrf1d-$b-$i.log 2>&1 ); rc=$?
  if [ $rc -ne 0 ]; then FAIL[$b]=$(( ${FAIL[$b]:-0} + 1 )); else rm -f $L/getrf1d-$b-$i.log; fi
done; done
for b in before-debug after-debug before after; do echo "dgetrf_1d_mpi $b: ${FAIL[$b]:-0} failures of $N" >> $S; done
echo "# end $(date -u +%FT%TZ)" >> $S
