#!/bin/bash
#SBATCH -J getrf18-repro
#SBATCH -p shared
#SBATCH -w caffeine
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH -t 01:00:00
#SBATCH -o /home/qcao3/dplasma/build-getrf18/results/job-%j.out
# Issue #18 on master 93f94d24 (PaRSEC 98debcdef), CPU-only release build cpu-base: reproduce before any change.
source /home/qcao3/dplasma/build-getrf18/common.sh
step "node $(hostname), $(nproc) cpus: $(taskset -pc $$ | cut -d: -f2)"
B=$T/cpu-base/tests
step "issue reproducer, 1 rank, N=20 t=2, 4 threads"
rep base-1d-onecore       10 $B/testing_dgetrf_1d  -c 4 -N 20 -t 2 -x -g 0 -- --mca bind_map file:$R/onecore
rep base-1d-unbound       10 $B/testing_dgetrf_1d  -c 4 -N 20 -t 2 -x -g 0
rep base-qrf-onecore      10 $B/testing_dgetrf_qrf -c 4 -N 20 -t 2 -x -g 0 -- --mca bind_map file:$R/onecore
rep base-qrf-unbound      10 $B/testing_dgetrf_qrf -c 4 -N 20 -t 2 -x -g 0
step "CI test dgetrf_1d_mpi (-N 378 -t 19 -P 1 -x -v=5), 4 ranks"
rep base-1d-mpi-shared    20 $MPIEXEC -n 4 --bind-to none $B/testing_dgetrf_1d -N 378 -t 19 -P 1 -x -v=5 -c 16 -g 0
rep base-1d-mpi-ownCores  20 $MPIEXEC -n 4 --map-by slot:PE=4 --bind-to core $B/testing_dgetrf_1d -N 378 -t 19 -P 1 -x -v=5 -c 4 -g 0
step done
