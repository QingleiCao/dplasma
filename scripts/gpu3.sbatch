#!/bin/bash
#SBATCH -p shared
#SBATCH --gres=gpu:1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH -t 00:40:00
#SBATCH -J pr178gpu3
# The 20 MPI tests of the gpu label need 4 slots (gpu2.sbatch had one task).
T=/home/qcao3/dplasma/build-pr178
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH MKL_NUM_THREADS=1
ulimit -c 0
echo "host $(hostname) $(date -u +%FT%TZ)"; nvidia-smi -L
for b in fix-cuda head-cuda; do
  echo "== ctest -L gpu -R _mpi, $b"
  cd $T/b-$b && ctest -L gpu -R _mpi --timeout 600 > $T/logs/ctest-gpu-mpi-$b.log 2>&1; grep -E "tests passed|Failed|Not Run|Timeout|Total Test" $T/logs/ctest-gpu-mpi-$b.log
done
echo "gpu3 done"
