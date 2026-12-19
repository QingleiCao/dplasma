#!/bin/bash
#SBATCH -p shared
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:20:00
#SBATCH -J pr178gpu
# LAPACK-storage dgemm / dpotrf on one GPU, partial last tiles (N=8000, NB=256 and N=1000, NB=96) and aligned (N=8192)
T=/home/qcao3/dplasma/build-pr178
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH MKL_NUM_THREADS=1
ulimit -c 0
echo "host $(hostname) $(date -u +%FT%TZ)"; nvidia-smi -L
for rep in 1 2 3; do for cfg in "1000 96" "8000 256" "8192 256"; do set -- $cfg; for b in base-cuda-x head-off-cuda fix-cuda; do
  o=$(timeout -k 10 -s KILL 300 $T/bin/lapack_mem_$b -N $1 -t $2 -c 8 -g 1 -- --mca device_show_statistics 1 2>&1); rc=$?
  echo "gpu $b N=$1 NB=$2 r=$rep exit=$rc | $(echo "$o" | grep -E "^(GEMM|POTRF)" | sed -E 's/ +N=.*PxQ=[0-9x]+ ://' | tr '\n' '|') $(echo "$o" | awk '/^TIME/{printf "%s %s s; ", $3, $4}') $(echo "$o" | grep -m1 -E "Segmentation|corrupt|double free|Abort|rror" | cut -c1-80)"
  [ $rep = 1 ] && echo "$o" | grep -iE "cuda|gpu|device" | head -12 | sed "s/^/   stat $b: /"
done; done; done
echo "gpu done"
