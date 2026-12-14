#!/bin/bash
#SBATCH -J getrf18-inline
#SBATCH -p shared
#SBATCH -w serotonin
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:20:00
#SBATCH -o /home/qcao3/dplasma/build-getrf18/results/job-%j.out
# Does an inline "--mca bind_map 0,0,0,0" (no file) put the 4 threads on one core, as the regression test would need?
source /home/qcao3/dplasma/build-getrf18/common.sh
step "node $(hostname), $(nproc) cpus: $(taskset -pc $$ | cut -d: -f2)"
for v in base fixb; do
  rep inline-$v-1d  10 $T/cpu-$v/tests/testing_dgetrf_1d  -N 20 -t 2 -c 4 -x -v=5 -- --mca bind_map 0,0,0,0
  rep inline-$v-qrf 10 $T/cpu-$v/tests/testing_dgetrf_qrf -N 20 -t 2 -c 4 -x -v=5 -- --mca bind_map 0,0,0,0
done
grep -h "oversubscription\|bind_map\|ignored" $R/inline-base-1d.1.log | head -5
step done
