#!/bin/bash
#SBATCH -p shared -w leconte -N1 -n1 -c 16 --gres=gpu:nvidia:2 -t 03:00:00 -J combo-leconte
#SBATCH -o /home/qcao3/dplasma/build-combo/logs/leconte-%j.out
# leconte: two of its Tesla V100s (hexane was held by a CI runner). The single-precision potrf workspace bug shows on V100s.
ulimit -c 0
T=/home/qcao3/dplasma/build-combo; L=$T/logs; S=$L/leconte-summary.txt
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
ALLOC=$CUDA_VISIBLE_DEVICES; V100=${ALLOC%%,*}; H100=${ALLOC#*,}   # first and second allocated V100 (H100 kept as the name of the second device)
{ echo "# CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; echo "# host $(hostname) start $(date -u +%FT%TZ) nproc=$(nproc)"; nvidia-smi -L; nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader; } > $S
[ -n "$V100" ] && [ -n "$H100" ] && [ "$V100" != "$H100" ] || { echo "GPU lookup failed" >> $S; exit 1; }
run() { local n=$1; shift; local t0=$(date +%s.%N); timeout -k 30 600 "$@" > $L/leconte-$n.log 2>&1; local rc=$?
  echo "$n rc=$rc $(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1fs", b-a}') cusolver_warnings=$(grep -c 'cusolverDn' $L/leconte-$n.log) declines=$(grep -c 'falling back to another incarnation' $L/leconte-$n.log) | $(grep -m1 -oE '[0-9.]+ gflops' $L/leconte-$n.log) | $(grep -E -m3 'CORRECT|SUSPICIOUS|suspicious|correct|INCORRECT' $L/leconte-$n.log | tr '\n' ' ' | cut -c1-160) | $(grep -m1 -iE 'segmentation|signal|abort|workspaces' $L/leconte-$n.log | cut -c1-90)" >> $S; }
# 0. cuSOLVER potrf workspace sizes per precision, each GPU (tools/bufsize.cu, CUDA 12.6)
for g in $V100; do CUDA_VISIBLE_DEVICES=$g $T/tools/bufsize 320 >> $S 2>&1; done
for v in before after; do
  B=$T/cuda-$v; cd $B
  echo "== $v src $(git -C $T/src-$v rev-parse --short=8 HEAD)" >> $S
  # 1. V100 alone: every single-GPU DPLASMA test
  CUDA_VISIBLE_DEVICES=$V100 timeout -k 30 3600 ctest -L dplasma -R '1gpu' --timeout 600 --output-on-failure > $L/leconte-$v-v100-1gpu.log 2>&1
  echo "$v V100 ctest -R 1gpu rc=$? $(grep -oE '[0-9]+% tests passed.*' $L/leconte-$v-v100-1gpu.log) | $(grep -oE 'Total Test time.*' $L/leconte-$v-v100-1gpu.log)" >> $S
  # 2. V100 alone: Cholesky and inversion, s and d, with device statistics; QR (first shape)
  for p in s d; do for r in potrf poinv; do
    CUDA_VISIBLE_DEVICES=$V100 run $v-v100-${p}$r $B/tests/testing_${p}$r -N 3200 -t 320 -g 1 -x -- --mca device_show_statistics 1
  done; done
  CUDA_VISIBLE_DEVICES=$V100 run $v-v100-dgeqrf $B/tests/testing_dgeqrf -M 1940 -N 1300 -K 97 -t 320 -x -g 1 -- --mca device_show_statistics 1
  # 3. two V100s: the 2-GPU and low-memory tests, and QR on two devices (three shapes)
  CUDA_VISIBLE_DEVICES=$H100,$V100 timeout -k 30 3600 ctest -L dplasma -R '2gpu|lowmem' --timeout 600 --output-on-failure > $L/leconte-$v-2gpu.log 2>&1
  echo "$v H100+V100 ctest -R 2gpu|lowmem rc=$? $(grep -oE '[0-9]+% tests passed.*' $L/leconte-$v-2gpu.log) | $(grep -oE 'Total Test time.*' $L/leconte-$v-2gpu.log)" >> $S
  i=0; for shape in "-M 1940 -N 1300 -K 97 -t 320" "-N 4096 -t 256 -i 32" "-M 8192 -N 4096 -t 256 -i 32"; do i=$((i+1))
    CUDA_VISIBLE_DEVICES=$H100,$V100 run $v-2gpu-dgeqrf-shape$i $B/tests/testing_dgeqrf $shape -x -g 2 -- --mca device_show_statistics 1
  done
done
# 4. V100 timing, interleaved: spotrf and dpotrf (control) at N=3200 and 9600, 5 repetitions
for rep in 1 2 3 4 5; do for N in 3200 9600; do for p in s d; do for v in before after; do
  CUDA_VISIBLE_DEVICES=$V100 run perf-$v-${p}potrf-N$N-r$rep $T/cuda-$v/tests/testing_${p}potrf -N $N -t 320 -g 1 -- --mca device_show_statistics 1
done; done; done; done
echo "# end $(date -u +%FT%TZ)" >> $S
