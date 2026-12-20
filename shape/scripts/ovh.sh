#!/bin/bash
#SBATCH -p shared -w serotonin -N1 -n1 -c 14 --mem=40G -t 01:30:00 -J shape-ovh
#SBATCH -o /home/qcao3/dplasma/build-jdf-shape/logs/ovh-%j.out
# Small tiles on one node: many short tasks, so that what the runtime does per task (now also: evaluate the shape of an input
# that comes from a task when the input is looked up) weighs as much as it can. Interleaved A/B, 5 repetitions.
source /home/qcao3/dplasma/build-jdf-shape/common.sh
TAG=ovh; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv; csvhead
NC=$(ncores)
echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) physical cores in cpuset: $NC load $(cut -d' ' -f1-3 /proc/loadavg)" >> $S
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm PARSEC_MCA_device_cuda_enabled=0
R=${REPS:-5}
ab ovh potrf-N9600-nb48        $R 600 "@B@/tests/testing_dpotrf -c $NC -g 0 -N 9600 -t 48"
ab ovh gemm-N4800-nb40         $R 600 "@B@/tests/testing_dgemm -c $NC -g 0 -M 4800 -N 4800 -K 4800 -t 40"
ab ovh geqrf-N7200-nb48        $R 600 "@B@/tests/testing_dgeqrf -c $NC -g 0 -N 7200 -t 48"
ab ovh getrf_nopiv-N9600-nb48  $R 600 "@B@/tests/testing_dgetrf_nopiv -c $NC -g 0 -N 9600 -t 48"
ab ovh trsm-N7200-nb40         $R 600 "@B@/tests/testing_dtrsm -c $NC -g 0 -M 7200 -N 7200 -t 40 -u L"
echo "# end $(date -u +%FT%TZ)" >> $S
