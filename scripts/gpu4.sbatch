#!/bin/bash
#SBATCH -p shared
#SBATCH --gres=gpu:1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH -t 00:40:00
#SBATCH -J pr178gpu4
# The two commits pushed to #178 (build min-cuda): LAPACK-storage reproducer and the whole gpu label.
T=/home/qcao3/dplasma/build-pr178
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH MKL_NUM_THREADS=1
ulimit -c 0
echo "host $(hostname) $(date -u +%FT%TZ)"; nvidia-smi -L; cat $T/logs/build-min-cuda.rev
for rep in 1 2 3; do for cfg in "1000 96" "8000 256" "8192 256"; do set -- $cfg; for b in min-cuda; do
  o=$(timeout -k 10 -s KILL 300 $T/bin/lapack_low_$b -N $1 -t $2 -c 8 -g 1 2>&1); rc=$?
  echo "gpu $b N=$1 NB=$2 r=$rep exit=$rc | $(echo "$o" | grep -E "^(GEMM|POTRF)" | sed -E 's/ +N=.*PxQ=[0-9x]+ ://; s/input rel.diff 0.000e\+00, //' | tr '\n' '|') $(echo "$o" | awk '/^TIME/{printf "%s %s s; ", $3, $4}') $(echo "$o" | grep -m1 -oE "no source for v[0-9]+ of data|Segmentation|corrupt|double free" )"
done; done; done
echo "== ctest -L gpu, min-cuda"
cd $T/b-min-cuda && ctest -L gpu --timeout 600 > $T/logs/ctest-gpu-min-cuda.log 2>&1; grep -E "tests passed|Failed|Not Run|Timeout|Total Test" $T/logs/ctest-gpu-min-cuda.log
echo "gpu4 done"
