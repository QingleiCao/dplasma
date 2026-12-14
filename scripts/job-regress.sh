#!/bin/bash
#SBATCH -J getrf18-regress
#SBATCH -p shared
#SBATCH -w serotonin
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:30:00
#SBATCH -o /home/qcao3/dplasma/build-getrf18/results/job-%j.out
# The new ctests dplasma_dgetrf_{1d,qrf}_onecore_shm, 10 times each: on master + the test commit (cpu-base,
# expected to fail) and on the fix branch (cpu-fixb = kernel fix + test commit, expected to pass).
source /home/qcao3/dplasma/build-getrf18/common.sh
step "node $(hostname), $(nproc) cpus: $(taskset -pc $$ | cut -d: -f2)"
for v in base fixb; do
  cd $T/cpu-$v
  ctest -N -R onecore | grep "Test *#"
  for t in dplasma_dgetrf_1d_onecore_shm dplasma_dgetrf_qrf_onecore_shm; do
    p=0; f=0
    for i in $(seq 1 10); do
      if ctest -R "^$t\$" --output-on-failure > $R/ctest-$v-$t.$i.log 2>&1; then p=$((p+1)); else f=$((f+1)); fi
    done
    echo "$v $t: passed=$p failed=$f"
  done
done
step done
