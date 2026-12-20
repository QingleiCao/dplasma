#!/bin/bash
#SBATCH -p shared -w serotonin -N1 -n1 -c 14 --mem=40G -t 00:40:00 -J shape-trsm
#SBATCH -o /home/qcao3/dplasma/build-jdf-shape/logs/fixtrsm-%j.out
# The dtrsm runs of ovh.sh, ovh2.sh and perfstat.sh again, with "-u L": without -u the tester passes an invalid uplo when it runs
# without -x, every kernel call returns with an error, and the run times tasks that do nothing. Those runs were discarded.
source /home/qcao3/dplasma/build-jdf-shape/common.sh
NC=$(ncores)
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm PARSEC_MCA_device_cuda_enabled=0
TAG=ovh; L=$T/logs/$TAG; S=$L/summary.txt; CSV=$T/logs/$TAG.csv
echo "# job ${SLURM_JOB_ID:-fixtrsm} (fixtrsm.sh) dtrsm again with -u L $(date -u +%FT%TZ)" >> $L/fixtrsm.txt
ab ovh trsm-N7200-nb40 5 600 "@B@/tests/testing_dtrsm -c $NC -g 0 -M 7200 -N 7200 -t 40 -u L"
TAG=ovh2; L=$T/logs/$TAG; S=$L/summary.txt; CSV=$T/logs/$TAG.csv
echo "# job ${SLURM_JOB_ID:-fixtrsm} (fixtrsm.sh) dtrsm again with -u L $(date -u +%FT%TZ)" >> $L/fixtrsm.txt
for nb in 24 48 96; do NOCHECK=1 ab ovh2 trsm-N7200-nb$nb 9 600 "@B@/tests/testing_dtrsm -c $NC -g 0 -M 7200 -N 7200 -t $nb -u L"; done
L=$T/logs/perf
for r in 1 2 3 4 5; do for v in before after; do
  perf stat -x, -e instructions:u,cycles:u,branch-misses:u,instructions:k,cycles:k -o $L/trsm48-$v-r$r.stat $T/cuda-$v/tests/testing_dtrsm -c $NC -g 0 -M 7200 -N 7200 -t 48 -u L > $L/trsm48-$v-r$r.log 2>&1
done; done
echo "# fixtrsm end $(date -u +%FT%TZ)" >> $L/summary.txt
