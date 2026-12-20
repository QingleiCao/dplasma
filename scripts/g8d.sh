#!/bin/bash
#SBATCH -p shared -w guyot -N1 -n1 -c 64 --hint=nomultithread --mem=500G --gres=gpu:nvidia:8 -t 01:30:00 -J pr191-g8d
#SBATCH -o /home/qcao3/dplasma/build-parsec-bump/logs/g8-%j.out
# guyot: more runs of the configurations of g8.sh in which two builds differed with p <= 0.05 after five runs
# (dpotrf with DTD on one A100, dgemm on eight), with the same four arms in the same balanced order, and DTD on eight.
#   O = master   N = update   S = shapes   X = S with PARSEC_MCA_device_shift_completion=1
source /home/qcao3/dplasma/build-parsec-bump/common.sh
TAG=${TAG:-g8d}; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv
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
C="-c 16"; ST="-- --mca device_show_statistics 1"
sweep stat potrf_dtd-1g-N30000-nb1000 1 12 "@A@/testing_dpotrf_dtd $C -g 1 -N 30000 -t 1000 $ST"
sweep stat potrf_dtd-1g-N60000-nb1000 1 8 "@A@/testing_dpotrf_dtd $C -g 1 -N 60000 -t 1000 $ST"
sweep stat gemm-8g-N60000-nb1000 8 8 "@A@/testing_dgemm $C -g 8 -M 60000 -N 60000 -K 60000 -t 1000 $ST"
sweep stat potrf_dtd-8g-N80000-nb1000 8 8 "@A@/testing_dpotrf_dtd $C -g 8 -N 80000 -t 1000 $ST"
echo "# end $(date -u +%FT%TZ)" >> $S
