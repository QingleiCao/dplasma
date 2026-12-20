#!/bin/bash
#SBATCH -p shared -w guyot -N1 -n1 -c 64 --hint=nomultithread --mem=500G --gres=gpu:nvidia:8 -t 01:30:00 -J pr191-g8f
#SBATCH -o /home/qcao3/dplasma/build-parsec-bump/logs/g8c-%j.out
# guyot, eight A100s, dgemm N=60000: is the difference between master and the update (-1.1 % over 13 runs, jobs 81237 and
# 81245) tied to how often the device-manager threads poll? Every run preloads proto/cudahook.so (see g8c.sh).
#   O = master (6ed3519e + PaRSEC 301bae27)      N = update (f08893e3 + PaRSEC 505a6312)
#   A = master, B = update, each with a wait of 10 microseconds after polling an event that is not complete
source /home/qcao3/dplasma/build-parsec-bump/common.sh
TAG=${TAG:-g8f}; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv
SH=/home/qcao3/dplasma/build-jdf-shape; PR=$T/proto; TESTS=$SH/cuda-after/tests
declare -A ENVV=([O]="" [N]="" [A]="CUDAHOOK_QUERY_PAUSE_NS=10000" [B]="CUDAHOOK_QUERY_PAUSE_NS=10000")
declare -A NC=([O]=16 [N]=16 [A]=16 [B]=16)
declare -A TD=([O]=$T/cuda-before/tests [N]=$T/cuda-after/tests [A]=$T/cuda-before/tests [B]=$T/cuda-after/tests)
ALLOC=$CUDA_VISIBLE_DEVICES; IFS=, read -r -a G <<< "$ALLOC"
gl() { local IFS=,; echo "${G[*]:0:$1}"; }
{ echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) cores $(ncores) CUDA_VISIBLE_DEVICES=$ALLOC"
  echo "# THP $(cat /sys/kernel/mm/transparent_hugepage/enabled) defrag $(cat /sys/kernel/mm/transparent_hugepage/defrag) $(grep -E 'MemTotal|MemFree' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
  nvidia-smi --query-gpu=index,name,pcie.link.gen.current,pcie.link.width.current,memory.used --format=csv,noheader; } >> $S
[ ${#G[@]} -ge 8 ] || { echo "fewer than 8 GPUs allocated, stop" >> $S; exit 1; }
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
EV=instructions:u,cycles:u,instructions:k,cycles:k,task-clock,context-switches
[ -f $CSV ] || echo "phase,config,ngpu,rep,pos,arm,time_s,gflops,rc,wall_s,busy_before,correct_lines,bad_lines" > $CSV
# one <phase> <config> <ngpu> <rep> <pos> <arm> <command with @A@ for the tests directory>; phase cg: CGSEC seconds of call graphs
one() { local ph=$1 cf=$2 ng=$3 rep=$4 pos=$5 a=$6; shift 6; local pre=$L/$cf-$ph-$a-r$rep; local cmd="${*//@A@/${TD[$a]}}"; cmd="${cmd//@C@/-c ${NC[$a]}}"
  export CUDA_VISIBLE_DEVICES=$(gl $ng)
  local wrap=""; [ $ph = stat ] && wrap="perf stat -x, -e $EV -o $pre.stat --"
  local ld=$(busy)
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -lms 100 -i $CUDA_VISIBLE_DEVICES > $pre.smi 2>/dev/null & local smi=$!
  local t0=$(date +%s.%N) rc
  if [ $ph = cg ]; then
    env LD_PRELOAD=$PR/cudahook.so CUDAHOOK_LOG=$pre.hook ${ENVV[$a]} $cmd > $pre.log 2>&1 & local pid=$!
    # the kernel starts when the last matrix is registered (CGREG registrations of 1 GB or more in the hook's log); a run
    # that registers nothing (DTD): when the first GPU has its memory reserved and computes
    local i u=- m=-; for i in $(seq 1 6000); do
      kill -0 $pid 2>/dev/null || break
      if [ ${CGREG:-1} -gt 0 ]; then [ "$(grep -cE 'register wall [0-9.]+ bytes [0-9]{10,} ' $pre.hook 2>/dev/null)" -ge ${CGREG:-1} ] && break; sleep 0.05
      else read -r u m < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -i ${G[0]} | tr -d ','); [[ "$u" =~ ^[0-9]+$ && "$m" =~ ^[0-9]+$ ]] && [ $u -ge 50 ] && [ $m -ge 30000 ] && break; sleep 0.1; fi; done
    if kill -0 $pid 2>/dev/null; then
      echo "kernel seen at $(date +%s.%N) util $u mem $m" > $pre.cg.txt
      grep -E "Rss|AnonHugePages" /proc/$pid/smaps_rollup >> $pre.cg.txt 2>/dev/null
      ls /proc/$pid/task | wc -l >> $pre.cg.txt
      perf record -q --call-graph dwarf,8192 -F 99 -p $pid -o /tmp/g8c-$$.data -- sleep ${CGSEC:-3} >> $pre.cg.txt 2>&1
    fi
    ( sleep 1200; kill -9 $pid 2>/dev/null ) & local wd=$!
    wait $pid; rc=$?; kill $wd 2>/dev/null
    if [ -f /tmp/g8c-$$.data ]; then local d=/tmp/g8c-$$.data
      perf report -i $d --no-children --sort dso --stdio 2>/dev/null | grep -v "^#" | grep "%" | head -40 > $pre.dso.txt
      perf report -i $d --no-children --sort dso,symbol -g none --stdio 2>/dev/null | grep -v "^#" | grep "%" | head -200 > $pre.sym.txt
      perf report -i $d --children --sort symbol -g none --stdio 2>/dev/null | grep -v "^#" | grep "%" | head -200 > $pre.incl.txt
      perf report -i $d --no-children --sort pid -g none --stdio 2>&1 | grep -v "^#" | grep "%" | head -80 > $pre.tid.txt
      perf report -i $d --no-children --sort symbol -G --symbol-filter=pthread_rwlock_rdlock --percent-limit 0.3 --stdio 2>/dev/null | grep -v "^#" | head -260 > $pre.rdlock.txt
      perf report -i $d --no-children --sort symbol -G --percent-limit 1.5 --stdio 2>/dev/null | grep -v "^#" | head -700 > $pre.callers.txt
      ls -la $d >> $pre.cg.txt; rm -f $d; fi
  else
    timeout -s KILL 1200 env LD_PRELOAD=$PR/cudahook.so CUDAHOOK_LOG=$pre.hook ${ENVV[$a]} $wrap $cmd > $pre.log 2>&1; rc=$?
  fi
  local wall=$(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1f", b-a}')
  kill $smi 2>/dev/null; wait $smi 2>/dev/null
  local tm=$(grep -a -m1 'TIME(s)' $pre.log | awk '{print $3}') gf=$(grep -a -m1 'TIME(s)' $pre.log | grep -oE '[0-9.]+ gflops' | head -1 | awk '{print $1}')
  local good=$(grep -a -ciE 'is CORRECT|PASSED' $pre.log) bad=$(grep -a -ciE 'suspicious|incorrect|is WRONG|FAILED' $pre.log)
  echo "$ph,$cf,$ng,$rep,$pos,$a,$tm,$gf,$rc,$wall,$ld,$good,$bad" >> $CSV; }
# sweep <phase> <config> <ngpu> <reps> "<arms>" <command>: the order of the arms rotates with the repetition
sweep() { local ph=$1 cf=$2 ng=$3 reps=$4; local -a arms=($5); shift 5; local rep pos k n=${#arms[@]}
  for rep in $(seq 1 $reps); do for pos in $(seq 1 $n); do k=$(( (pos - 1 + rep - 1) % n )); (( rep % 2 )) || k=$(( n - 1 - k ))
      one $ph $cf $ng $rep $pos ${arms[$k]} "$@"; done; done
  echo "# $ph $cf done $(date -u +%T)" >> $S; }
C="@C@"; ST="-- --mca device_show_statistics 1"; R=${REPS:-4}
potrf() { echo "@A@/testing_dpotrf $C -g $1 -N $2 -t 1000 $3 $ST"; }
gemm()  { echo "@A@/testing_dgemm $C -g $1 -M $2 -N $2 -K $2 -t 1000 $3 $ST"; }
sweep stat gemm-8g-N60000-nb1000 8 ${REPS:-12} "O N A B" $(gemm 8 60000)
echo "# part 1 done $(date -u +%FT%TZ)" >> $S
# call graphs of the kernel on the two builds
for a in O N O N; do r=$(( ${r:-0} + 1 )); CGSEC=3 CGREG=3 one cg gemm-8g-N60000-nb1000 8 $(( (r + 1) / 2 )) 1 $a $(gemm 8 60000); done
echo "# end $(date -u +%FT%TZ)" >> $S
