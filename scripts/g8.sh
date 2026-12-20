#!/bin/bash
#SBATCH -p shared -w guyot -N1 -n1 -c 64 --hint=nomultithread --mem=500G --gres=gpu:nvidia:8 -t 04:00:00 -J pr191-g8
#SBATCH -o /home/qcao3/dplasma/build-parsec-bump/logs/g8-%j.out
# guyot, 1, 2, 4 and 8 A100s: the three builds of the pull request, and one candidate improvement, side by side.
#   O = master (6ed3519e + PaRSEC 301bae27)      N = update (f08893e3 + PaRSEC 505a6312)
#   S = shapes (cde754a7, same PaRSEC)           X = S with PARSEC_MCA_device_shift_completion=1 (new in PaRSEC, off by default)
# Phases: stat   every run under perf stat, with a 100 ms sampler of the GPUs' utilization (nvidia-smi)
#         record one run per arm and GPU count under perf record (dpotrf)
#         check  -x runs (dpotrf, dpotrf_dtd at N=40000; dgemm at N=10000, whose check recomputes the product on one core)
# The order of the arms within a repetition is balanced over positions (Williams design).
source /home/qcao3/dplasma/build-parsec-bump/common.sh
TAG=${TAG:-g8}; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv
SH=/home/qcao3/dplasma/build-jdf-shape
declare -A DIR=([O]=$T/cuda-before [N]=$T/cuda-after [S]=$SH/cuda-after [X]=$SH/cuda-after)
declare -A ENVV=([O]="" [N]="" [S]="" [X]="PARSEC_MCA_device_shift_completion=1")
ALLOC=$CUDA_VISIBLE_DEVICES; IFS=, read -r -a G <<< "$ALLOC"
gl() { local IFS=,; echo "${G[*]:0:$1}"; }
{ echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) cores $(ncores) ($(grep Cpus_allowed_list /proc/self/status | cut -f2)) CUDA_VISIBLE_DEVICES=$ALLOC perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid)"
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader; } >> $S
[ ${#G[@]} -ge 8 ] || { echo "fewer than 8 GPUs allocated, stop" >> $S; exit 1; }
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
EV=instructions:u,cycles:u,instructions:k,cycles:k,task-clock,context-switches
perf stat -e instructions:u true > /dev/null 2>&1 && HAVEPERF=1 || HAVEPERF=0
echo "# perf usable: $HAVEPERF" >> $S
[ -f $CSV ] || echo "phase,config,ngpu,rep,pos,arm,time_s,gflops,rc,wall_s,busy_before,correct_lines,bad_lines" > $CSV
# one <phase> <config> <ngpu> <rep> <pos> <arm> <command with @A@ for the arm's tests directory>
one() { local ph=$1 cf=$2 ng=$3 rep=$4 pos=$5 a=$6; shift 6; local pre=$L/$cf-$ph-$a-r$rep; local cmd="${*//@A@/${DIR[$a]}/tests}"
  export CUDA_VISIBLE_DEVICES=$(gl $ng)
  local wrap=""; local data=/tmp/g8-$$-$a.data
  if [ $HAVEPERF = 1 ]; then case $ph in stat) wrap="perf stat -x, -e $EV -o $pre.stat --";; record) wrap="perf record -q -F 499 -o $data --";; esac; fi
  local ld=$(busy)
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -lms 100 -i $CUDA_VISIBLE_DEVICES > $pre.smi 2>/dev/null & local smi=$!
  local t0=$(date +%s.%N)
  timeout -s KILL 1200 env ${ENVV[$a]} $wrap $cmd > $pre.log 2>&1; local rc=$?
  local wall=$(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1f", b-a}')
  kill $smi 2>/dev/null; wait $smi 2>/dev/null
  if [ $ph = record ] && [ -f $data ]; then
    perf report -i $data --no-children --sort dso --stdio 2>/dev/null | grep -v "^#" | grep "%" | head -40 > $pre.dso.txt
    perf report -i $data --no-children --sort dso,symbol --stdio 2>/dev/null | grep -v "^#" | grep "%" | head -300 > $pre.sym.txt; rm -f $data; fi
  local tm=$(grep -a -m1 'TIME(s)' $pre.log | awk '{print $3}') gf=$(grep -a -m1 'TIME(s)' $pre.log | grep -oE '[0-9.]+ gflops' | head -1 | awk '{print $1}')
  local good=$(grep -a -ciE 'is CORRECT|PASSED' $pre.log) bad=$(grep -a -ciE 'suspicious|incorrect|is WRONG|FAILED' $pre.log)
  echo "$ph,$cf,$ng,$rep,$pos,$a,$tm,$gf,$rc,$wall,$ld,$good,$bad" >> $CSV; }
W=("O N X S" "N S O X" "S X N O" "X O S N")
# sweep <phase> <config> <ngpu> <reps> <command>
sweep() { local ph=$1 cf=$2 ng=$3 reps=$4; shift 4; local rep pos a
  for rep in $(seq 1 $reps); do pos=0; for a in ${W[$(( (rep-1) % 4 ))]}; do pos=$((pos+1)); one $ph $cf $ng $rep $pos $a "$@"; done; done
  echo "# $ph $cf done $(date -u +%T)" >> $S; }
R=${REPS:-5}; C="-c 16"; ST="-- --mca device_show_statistics 1"
declare -A NP=([1]=40000 [2]=60000 [4]=80000 [8]=100000) NG_=([1]=30000 [2]=40000 [4]=50000 [8]=60000) ND=([1]=30000 [2]=40000 [4]=60000 [8]=80000)
if [ -n "$SMOKE" ]; then   # a few minutes: one repetition of the smallest of each kind, on 2 and 8 GPUs
  sweep stat potrf-2g-N20000-nb1000 2 1 "@A@/testing_dpotrf $C -g 2 -N 20000 -t 1000 $ST"
  sweep record potrf-8g-N20000-nb1000 8 1 "@A@/testing_dpotrf $C -g 8 -N 20000 -t 1000 $ST"
  sweep check potrf-8g-N10000-check 8 1 "@A@/testing_dpotrf $C -g 8 -N 10000 -t 1000 -x $ST"
  echo "# smoke end $(date -u +%FT%TZ)" >> $S; exit 0
fi
# 1. dpotrf (PTG), the problem growing with the number of GPUs; then the same problem (N=80000) on 1, 2 and 8
for g in 1 2 4 8; do sweep stat potrf-${g}g-N${NP[$g]}-nb1000 $g $R "@A@/testing_dpotrf $C -g $g -N ${NP[$g]} -t 1000 $ST"; done
for g in 1 2 8; do sweep stat potrf-${g}g-N80000-nb1000 $g $R "@A@/testing_dpotrf $C -g $g -N 80000 -t 1000 $ST"; done
echo "# part 1 done $(date -u +%FT%TZ)" >> $S
# 2. dgemm (PTG) and dpotrf (DTD)
for g in 1 2 4 8; do sweep stat gemm-${g}g-N${NG_[$g]}-nb1000 $g $R "@A@/testing_dgemm $C -g $g -M ${NG_[$g]} -N ${NG_[$g]} -K ${NG_[$g]} -t 1000 $ST"; done
for g in 1 2 4 8; do sweep stat potrf_dtd-${g}g-N${ND[$g]}-nb1000 $g $R "@A@/testing_dpotrf_dtd $C -g $g -N ${ND[$g]} -t 1000 $ST"; done
echo "# part 2 done $(date -u +%FT%TZ)" >> $S
# 3. sampled profile, one run per arm
for g in 1 2 4 8; do sweep record potrf-${g}g-N${NP[$g]}-nb1000 $g 1 "@A@/testing_dpotrf $C -g $g -N ${NP[$g]} -t 1000 $ST"; done
echo "# part 3 done $(date -u +%FT%TZ)" >> $S
# 4. correctness: -x before the "--"
for g in 1 2 4 8; do sweep check potrf-${g}g-N40000-check $g 1 "@A@/testing_dpotrf $C -g $g -N 40000 -t 1000 -x $ST"; done
sweep check potrf_dtd-8g-N40000-check 8 1 "@A@/testing_dpotrf_dtd $C -g 8 -N 40000 -t 1000 -x $ST"
sweep check gemm-8g-N10000-check 8 1 "@A@/testing_dgemm $C -g 8 -M 10000 -N 10000 -K 10000 -t 1000 -x $ST"
for g in 1 2 4; do
  one check potrf_dtd-${g}g-N40000-check $g 1 1 X "@A@/testing_dpotrf_dtd $C -g $g -N 40000 -t 1000 -x $ST"
  one check gemm-${g}g-N10000-check $g 1 1 X "@A@/testing_dgemm $C -g $g -M 10000 -N 10000 -K 10000 -t 1000 -x $ST"
done
echo "# end $(date -u +%FT%TZ)" >> $S
