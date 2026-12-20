#!/bin/bash
#SBATCH -p shared -w serotonin -N1 -n1 -c 14 --mem=40G -t 00:30:00 -J shape-perf
#SBATCH -o /home/qcao3/dplasma/build-jdf-shape/logs/perfstat-%j.out
# Where does the ~1% of dgemm with small tiles go? Count user-space instructions, cycles and branch misses of the two builds
# (perf stat, 5 runs each, alternating), then sample both with perf record and list the symbols whose share changes.
source /home/qcao3/dplasma/build-jdf-shape/common.sh
L=$T/logs/perf; mkdir -p $L; NC=$(ncores)
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm PARSEC_MCA_device_cuda_enabled=0
echo "# job $SLURM_JOB_ID host $(hostname) cores $NC $(date -u +%FT%TZ)" > $L/summary.txt
for cfg in "gemm40:testing_dgemm -c $NC -g 0 -M 4800 -N 4800 -K 4800 -t 40" "trsm48:testing_dtrsm -c $NC -g 0 -M 7200 -N 7200 -t 48 -u L" "potrf48:testing_dpotrf -c $NC -g 0 -N 9600 -t 48"; do
  n=${cfg%%:*}; c=${cfg#*:}
  for r in 1 2 3 4 5; do for v in before after; do
    perf stat -x, -e instructions:u,cycles:u,branch-misses:u,instructions:k,cycles:k -o $L/$n-$v-r$r.stat $T/cuda-$v/tests/$c > $L/$n-$v-r$r.log 2>&1
  done; done
  for v in before after; do perf record -q -F 2000 -g -o $L/$n-$v.data $T/cuda-$v/tests/$c > $L/$n-$v-rec.log 2>&1
    perf report -i $L/$n-$v.data --no-children --sort symbol --stdio 2>/dev/null | grep -v "^#" | grep "%" | head -60 > $L/$n-$v.report.txt
    perf report -i $L/$n-$v.data --no-children --sort dso --stdio 2>/dev/null | grep -v "^#" | grep "%" | head -12 > $L/$n-$v.dso.txt; done
done
echo "# end $(date -u +%FT%TZ)" >> $L/summary.txt
