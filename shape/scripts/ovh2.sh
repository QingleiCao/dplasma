#!/bin/bash
#SBATCH -p shared -w serotonin -N1 -n1 -c 14 --mem=40G -t 01:30:00 -J shape-ovh2
#SBATCH -o /home/qcao3/dplasma/build-jdf-shape/logs/ovh-%j.out
# Small tiles on one node: many short tasks, so that what the runtime does per task (now also: evaluate the shape of an input
# that comes from a task when the input is looked up) weighs as much as it can. Interleaved A/B, 5 repetitions.
source /home/qcao3/dplasma/build-jdf-shape/common.sh
TAG=ovh2; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv; csvhead
NC=$(ncores)
echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) physical cores in cpuset: $NC load $(cut -d' ' -f1-3 /proc/loadavg)" >> $S
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm PARSEC_MCA_device_cuda_enabled=0
R=${REPS:-5}
for nb in 24 40 80 160; do ab ovh2 gemm-N4800-nb$nb $R 600 "@B@/tests/testing_dgemm -c $NC -g 0 -M 4800 -N 4800 -K 4800 -t $nb"; done
for nb in 24 48 96; do ab ovh2 trsm-N7200-nb$nb $R 600 "@B@/tests/testing_dtrsm -c $NC -g 0 -M 7200 -N 7200 -t $nb -u L"; done
echo "# end $(date -u +%FT%TZ)" >> $S
