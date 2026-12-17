#!/bin/bash
#SBATCH -p shared -w hexane -N1 -n1 -c 16 --gres=gpu:nvidia:2 -t 02:00:00 -J ws-hexane
#SBATCH -o /home/qcao3/dplasma/build-combo/logs/hexane-ws-%j.out
# hexane (fallback for leconte job 80200), one H100 PCIe and one Tesla V100-PCIE-16GB: the per-run QR workspaces (fix of the review finding) against the PR head d77c5c9e.
# new = cuda-after rebuilt with the fix; old/new QR binaries = repro-wsize/repro_dgeqrf2-d77c5c9e and repro_dgeqrf2
# (testing_dgeqrf plus the REPRO options, statically linked; without REPRO_* set they run testing_dgeqrf unchanged).
ulimit -c 0
T=/home/qcao3/dplasma/build-combo; L=$T/logs/ws; S=$L/hexane-summary.txt; R=$T/repro-wsize
mkdir -p $L
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
# G1 = the V100 (one-GPU runs), G2 = the H100; by UUID, as in hexane.sh
G1=$(nvidia-smi -L | grep V100 | grep -oE 'GPU-[0-9a-f-]+'); G2=$(nvidia-smi -L | grep H100 | grep -oE 'GPU-[0-9a-f-]+')
{ echo "# CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; echo "# host $(hostname) start $(date -u +%FT%TZ) nproc=$(nproc) src $(git -C $T/src-after rev-parse --short=8 HEAD)+fix"; nvidia-smi -L; nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader; } > $S
[ -n "$G1" ] && [ -n "$G2" ] && [ "$G1" != "$G2" ] || { echo "GPU lookup failed" >> $S; exit 1; }
run() { local n=$1; shift; local t0=$(date +%s.%N); timeout -k 30 600 "$@" > $L/hexane-$n.log 2>&1; local rc=$?
  echo "$n rc=$rc $(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1fs", b-a}') | $(grep -m1 -oE '[0-9.]+ gflops' $L/hexane-$n.log) | $(grep -cE 'is CORRECT' $L/hexane-$n.log) correct, $(grep -cE 'suspicious' $L/hexane-$n.log) suspicious | $(grep -m1 -iE 'segmentation|signal|abort|workspaces' $L/hexane-$n.log | cut -c1-90)" >> $S; }
B=$T/cuda-after; cd $B
# 1. suites with the fix: one V100, then two
CUDA_VISIBLE_DEVICES=$G1 timeout -k 30 3600 ctest -L dplasma -R '1gpu' --timeout 600 --output-on-failure > $L/hexane-v100-1gpu.log 2>&1
echo "V100 ctest -R 1gpu rc=$? $(grep -oE '[0-9]+% tests passed.*' $L/hexane-v100-1gpu.log) | $(grep -oE 'Total Test time.*' $L/hexane-v100-1gpu.log)" >> $S
CUDA_VISIBLE_DEVICES=$G1,$G2 timeout -k 30 3600 ctest -L dplasma -R '2gpu|lowmem' --timeout 600 --output-on-failure > $L/hexane-2gpu.log 2>&1
echo "H100+V100 ctest -R 2gpu|lowmem rc=$? $(grep -oE '[0-9]+% tests passed.*' $L/hexane-2gpu.log) | $(grep -oE 'Total Test time.*' $L/hexane-2gpu.log)" >> $S
# 2. QR correctness with the fix: one V100 (first shape), two V100s (three shapes)
CUDA_VISIBLE_DEVICES=$G1 run v100-dgeqrf $B/tests/testing_dgeqrf -M 1940 -N 1300 -K 97 -t 320 -x -g 1 -- --mca device_show_statistics 1
i=0; for shape in "-M 1940 -N 1300 -K 97 -t 320" "-N 4096 -t 256 -i 32" "-M 8192 -N 4096 -t 256 -i 32"; do i=$((i+1))
  CUDA_VISIBLE_DEVICES=$G1,$G2 run 2gpu-dgeqrf-shape$i $B/tests/testing_dgeqrf $shape -x -g 2 -- --mca device_show_statistics 1
done
# 3. the reproducer on two V100s: small-tile QR, no release, then the 1536-tile QR; old and new
for i in 1 2 3; do for v in d77c5c9e fix; do
  bin=$R/repro_dgeqrf2; [ $v = d77c5c9e ] && bin=$R/repro_dgeqrf2-d77c5c9e
  CUDA_VISIBLE_DEVICES=$G1,$G2 run repro-B-$v-$i env REPRO_FIRST_NB=320 REPRO_FIRST_IB=32 REPRO_FIRST_N=3200 REPRO_RELEASE=0 \
      $bin -M 7680 -N 7680 -t 1536 -i 96 -x -g 2 -c 16 -- --mca device_show_statistics 1
done; done
# 4. QR timing on two V100s, old and new interleaved, three shapes, 5 repetitions (no check)
for rep in 1 2 3 4 5; do i=0; for shape in "-M 1940 -N 1300 -K 97 -t 320" "-N 4096 -t 256 -i 32" "-M 8192 -N 4096 -t 256 -i 32"; do i=$((i+1))
  for v in d77c5c9e fix; do
    bin=$R/repro_dgeqrf2; [ $v = d77c5c9e ] && bin=$R/repro_dgeqrf2-d77c5c9e
    CUDA_VISIBLE_DEVICES=$G1,$G2 run perf-2gpu-$v-shape$i-r$rep $bin $shape -g 2 -c 16
  done
done; done
echo "# end $(date -u +%FT%TZ)" >> $S
