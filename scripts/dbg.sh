#!/bin/bash
#SBATCH -p shared -w guyot -N1 -n1 -c 32 --hint=nomultithread --mem=100G -t 05:00:00 -J bump-dbg
#SBATCH -o /home/qcao3/dplasma/build-parsec-bump/logs/dbg-%j.out
# Debug builds (assertions on) of both versions and the non-GPU DPLASMA tests, on guyot CPUs.
source /home/qcao3/dplasma/build-parsec-bump/common.sh
L=$T/logs/dbg; mkdir -p $L; S=$L/summary.txt
echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) cores $(ncores)" >> $S
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
for v in after before; do $T/build.sh $v Debug >> $S 2>&1; done
export PARSEC_MCA_device_cuda_enabled=0
for v in after before; do
  [ -x $T/cuda-$v-debug/tests/testing_dpotrf ] || continue
  cd $T/cuda-$v-debug
  flock .ctest.lock timeout -k 30 7200 ctest -L dplasma -LE gpu --timeout 300 --output-on-failure > $L/ctest-cpu-$v.log 2>&1
  echo "ctest debug cpu $v rc=$? | $(grep -oE '[0-9]+% tests passed.*' $L/ctest-cpu-$v.log) | $(grep -oE 'Total Test time.*' $L/ctest-cpu-$v.log) | $(date -u +%T)" >> $S
done
echo "# end $(date -u +%FT%TZ)" >> $S
