#!/bin/bash
#SBATCH -p shared -N2 --ntasks-per-node=2 -c 8 --mem=40G -t 01:30:00 -J bump-slow2
#SBATCH -o /home/qcao3/dplasma/build-parsec-bump/logs/slow2-%j.out
# Second part of slow.sh (whose sampled phase hung: a second mpiexec cannot start while one runs in the background).
# Same arms and order. (1) dgemm on ONE node, one process with 8 cores, on a00 and then on caffeine: is one binary slower with no
# network at all? (2) the two-node dgemm with a 50 ms sampler of the byte counters inside each rank's wrapper. (3) two-node dpotrf.
source /home/qcao3/dplasma/build-parsec-bump/common.sh
TAG=slow2; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv
declare -A DIR=([O]=$T/cuda-before [N]=$T/cuda-after [S]=/home/qcao3/dplasma/build-jdf-shape/cuda-after [C]=/home/qcao3/dplasma/build-jdf-shape/cuda-before)
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm,tcp OMPI_MCA_btl_tcp_if_include=10.0.0.0/24
echo "# job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST start $(date -u +%FT%TZ)" >> $S
R4="mpiexec --map-by ppr:2:node:PE=4 --bind-to core"
[ -f $CSV ] || echo "phase,config,rep,pos,arm,time_s,gflops,rc,wall_s,busy_before" > $CSV
# one <phase> <config> <rep> <pos> <arm> <launcher with @A@ for the arm's tests directory, @P@ for the log prefix>
one() { local ph=$1 cf=$2 rep=$3 pos=$4 a=$5; shift 5; local pre=$L/$cf-$ph-$a-r$rep; local cmd="${*//@A@/${DIR[$a]}/tests}"; cmd="${cmd//@P@/$pre.net}"
  local ld=$(busy) t0=$(date +%s.%N)
  timeout -s KILL 600 bash -c "$cmd" > $pre.log 2>&1; local rc=$?
  local wall=$(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1f", b-a}')
  local tm=$(grep -a -m1 'TIME(s)' $pre.log | awk '{print $3}') gf=$(grep -a -m1 'TIME(s)' $pre.log | grep -oE '[0-9.]+ gflops' | head -1 | awk '{print $1}')
  echo "$ph,$cf,$rep,$pos,$a,$tm,$gf,$rc,$wall,$ld" >> $CSV; }
W=("O N C S" "N S O C" "S C N O" "C O S N")
sweep() { local ph=$1 cf=$2 reps=$3; shift 3; local rep pos a
  for rep in $(seq 1 $reps); do pos=0; for a in ${W[$(( (rep-1) % 4 ))]}; do pos=$((pos+1)); one $ph $cf $rep $pos $a "$@"; done; done
  echo "# $ph $cf done $(date -u +%T)" >> $S; }
G1="-g 0 -M 10000 -N 10000 -K 10000 -t 320"
for h in $(scontrol show hostnames $SLURM_JOB_NODELIST); do
  sweep timed gemm-1p-$h-N10000-nb320 12 "mpiexec --host $h:8 -n 1 --map-by slot:PE=8 --bind-to core @A@/testing_dgemm -c 8 $G1"; done
sweep sampled gemm-4r-N10000-nb320 6 "$R4 $T/withsample.sh @P@ @A@/testing_dgemm -P 2 -c 4 $G1"
sweep timed potrf-4r-N12000-nb320 8 "$R4 @A@/testing_dpotrf -P 2 -c 4 -g 0 -N 12000 -t 320"
echo "# end $(date -u +%FT%TZ)" >> $S
