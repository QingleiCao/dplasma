#!/bin/bash
#SBATCH -J getrf18-mpi16
#SBATCH -p shared
#SBATCH -w caffeine
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH -t 01:00:00
#SBATCH -o /home/qcao3/dplasma/build-getrf18/results/job-%j.out
# CI's dplasma_dgetrf_1d_mpi on 4 ranks sharing 16 CPUs (the allocation in which job 77664 saw 3/20 failures on
# master), base vs fixb alternated run by run so that both see the same node conditions.
source /home/qcao3/dplasma/build-getrf18/common.sh
step "node $(hostname), $(nproc) cpus: $(taskset -pc $$ | cut -d: -f2)"
CI="-N 378 -t 19 -P 1 -x -v=5 -g 0 -c 16"
for i in $(seq 1 6); do
  for v in base fixb; do
    rep mpi16-$v-1d-r$i 10 $MPIEXEC -n 4 --bind-to none $T/cpu-$v/tests/testing_dgetrf_1d $CI
  done
done
for i in 1 2 3; do
  for v in base fixb; do
    rep mpi16-$v-qrf-r$i 10 $MPIEXEC -n 4 --bind-to none $T/cpu-$v/tests/testing_dgetrf_qrf -N 378 -t 19 -i 7 -P 1 -x -g 0 -c 16
  done
done
step done
