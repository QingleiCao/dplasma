#!/bin/bash
#SBATCH -p shared -w methane -N1 -n1 -c 32 --hint=nomultithread --mem=64G -t 01:30:00 -J bump-slowcpu
#SBATCH -o /home/qcao3/dplasma/build-parsec-bump/logs/slowcpu-%j.out
# One node (methane, 32 cores): do the single slow runs of the report of #191 (dgemm 37% and dgeqrf 8% below the median, each one
# run of five with the new PaRSEC) come back? Arms as in slow.sh, 16 repetitions each, Williams order; busy_before = share of the
# node's CPUs in use by anything during the 2 s before the run.
source /home/qcao3/dplasma/build-parsec-bump/common.sh
TAG=slowcpu; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv
declare -A DIR=([O]=$T/cuda-before [N]=$T/cuda-after [S]=/home/qcao3/dplasma/build-jdf-shape/cuda-after [C]=/home/qcao3/dplasma/build-jdf-shape/cuda-before)
NC=$(ncores); echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) cores $NC" >> $S
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm PARSEC_MCA_device_cuda_enabled=0
[ -f $CSV ] || echo "phase,config,rep,pos,arm,time_s,gflops,rc,wall_s,busy_before" > $CSV
one() { local ph=$1 cf=$2 rep=$3 pos=$4 a=$5; shift 5; local log=$L/$cf-$a-r$rep.log ld=$(busy) t0=$(date +%s.%N)
  timeout -s KILL 600 ${DIR[$a]}/tests/$* > $log 2>&1; local rc=$?
  local wall=$(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1f", b-a}')
  local tm=$(grep -a -m1 'TIME(s)' $log | awk '{print $3}') gf=$(grep -a -m1 'TIME(s)' $log | grep -oE '[0-9.]+ gflops' | head -1 | awk '{print $1}')
  echo "$ph,$cf,$rep,$pos,$a,$tm,$gf,$rc,$wall,$ld" >> $CSV; }
W=("O N C S" "N S O C" "S C N O" "C O S N")
for rep in $(seq 1 16); do pos=0; for a in ${W[$(( (rep-1) % 4 ))]}; do pos=$((pos+1)); one timed gemm-N16000-nb320 $rep $pos $a testing_dgemm -c $NC -g 0 -M 16000 -N 16000 -K 16000 -t 320; done; done
for rep in $(seq 1 16); do pos=0; for a in ${W[$(( (rep-1) % 4 ))]}; do pos=$((pos+1)); one timed geqrf-N20000-nb320 $rep $pos $a testing_dgeqrf -c $NC -g 0 -N 20000 -t 320; done; done
echo "# end $(date -u +%FT%TZ)" >> $S
