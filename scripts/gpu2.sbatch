#!/bin/bash
#SBATCH -p shared
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:40:00
#SBATCH -J pr178gpu2
T=/home/qcao3/dplasma/build-pr178
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH MKL_NUM_THREADS=1
ulimit -c 0
echo "host $(hostname) $(date -u +%FT%TZ)"; nvidia-smi -L
for rep in 1 2 3; do for cfg in "1000 96" "8000 256" "8192 256"; do set -- $cfg; for b in base-cuda-x head-cuda head-off-cuda fix-cuda; do
  o=$(timeout -k 10 -s KILL 300 $T/bin/lapack_low_$b -N $1 -t $2 -c 8 -g 1 2>&1); rc=$?
  echo "gpu $b N=$1 NB=$2 r=$rep exit=$rc | $(echo "$o" | grep -E "^(GEMM|POTRF)" | sed -E 's/ +N=.*PxQ=[0-9x]+ ://; s/input rel.diff 0.000e\+00, //' | tr '\n' '|') $(echo "$o" | awk '/^TIME/{printf "%s %s s; ", $3, $4}') $(echo "$o" | grep -m1 -oE "no source for v[0-9]+ of data|Segmentation|corrupt|double free" )"
done; done; done
echo "== ctest -L gpu, fix-cuda"
cd $T/b-fix-cuda && ctest -L gpu --timeout 600 > $T/logs/ctest-gpu-fix-cuda.log 2>&1; grep -E "tests passed|Failed|Not Run|Timeout|Total Test" $T/logs/ctest-gpu-fix-cuda.log
echo "== ctest -L gpu, head-cuda"
cd $T/b-head-cuda && ctest -L gpu --timeout 600 > $T/logs/ctest-gpu-head-cuda.log 2>&1; grep -E "tests passed|Failed|Not Run|Timeout|Total Test" $T/logs/ctest-gpu-head-cuda.log
echo "gpu2 done"
