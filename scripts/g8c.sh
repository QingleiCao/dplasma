#!/bin/bash
#SBATCH -p shared -w guyot -N1 -n1 -c 64 --hint=nomultithread --mem=500G --gres=gpu:nvidia:8 -t 02:00:00 -J pr191-g8c
#SBATCH -o /home/qcao3/dplasma/build-parsec-bump/logs/g8c-%j.out
# guyot, 1 to 8 A100s, the shapes build (cde754a7 + PaRSEC 505a6312): where the time goes, and what could shorten it.
# Every run preloads proto/cudahook.so, which logs how long CUDA takes to register (pin) and unregister host memory.
#   D = defaults                           U = registration skipped (CUDAHOOK_NOREG=1): transfers from pageable memory
#   C = the matrix registered as 8 pieces, each from its own thread (CUDAHOOK_CHUNKS=8); smoke test only: no faster, and a
#       transfer of a tile that lies across two pieces fails (logs/g8csmoke)
#   Q, T = each device-manager thread waits 2, 10 microseconds after polling an event that is not complete
#       (CUDAHOOK_QUERY_PAUSE_NS), to poll, and take the CUDA runtime's lock, less often
#   R = registrations kept between taskpools (CUDAHOOK_KEEP=1), for a run of several taskpools on one matrix (-x)
# dpotrf (DTD) runs proto/testing_dpotrf_dtd_pin, the shapes build's tester plus an optional registration of the matrix:
#   D = as the tester is (no registration) P = DTD_PIN=1, the matrix registered before the timed part
#   K, H = device_load_balance_skew 0, 100 W = dtd_window_size 2000 with dtd_threshold_size 1000 (defaults 8000, 4000)
# Phases: reg    one run per GPU count, for the registration log
#         cg     perf record with call graphs, attached while the GPUs compute (the kernel only)
#         stat   timed runs, interleaved, under perf stat and the 100 ms nvidia-smi sampler
#         check  -x runs of the candidates
source /home/qcao3/dplasma/build-parsec-bump/common.sh
TAG=${TAG:-g8c}; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv
SH=/home/qcao3/dplasma/build-jdf-shape; PR=$T/proto; TESTS=$SH/cuda-after/tests
declare -A ENVV=([D]="" [U]="CUDAHOOK_NOREG=1" [C]="CUDAHOOK_CHUNKS=8" [R]="CUDAHOOK_KEEP=1" [Q]="CUDAHOOK_QUERY_PAUSE_NS=2000" [T]="CUDAHOOK_QUERY_PAUSE_NS=10000" [P]="DTD_PIN=1" [K]="PARSEC_MCA_device_load_balance_skew=0" [H]="PARSEC_MCA_device_load_balance_skew=100"
                 [W]="PARSEC_MCA_dtd_window_size=2000 PARSEC_MCA_dtd_threshold_size=1000")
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
one() { local ph=$1 cf=$2 ng=$3 rep=$4 pos=$5 a=$6; shift 6; local pre=$L/$cf-$ph-$a-r$rep; local cmd="${*//@A@/$TESTS}"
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
C="-c 16"; ST="-- --mca device_show_statistics 1"; R=${REPS:-3}
potrf() { echo "@A@/testing_dpotrf $C -g $1 -N $2 -t 1000 $3 $ST"; }
gemm()  { echo "@A@/testing_dgemm $C -g $1 -M $2 -N $2 -K $2 -t 1000 $3 $ST"; }
dtd()   { echo "$PR/testing_dpotrf_dtd_pin $C -g $1 -N $2 -t 1000 $3 $ST"; }
if [ -n "$SMOKE" ]; then
  CGSEC=3 one cg potrf-1g-N60000-nb1000 1 1 1 D $(potrf 1 60000)
  CGSEC=2 CGREG=3 one cg gemm-8g-N40000-nb1000 8 1 1 D $(gemm 8 40000)
  CGSEC=2 CGREG=0 one cg potrf_dtd-8g-N60000-nb1000 8 1 1 D $(dtd 8 60000)
  for a in D R; do one check potrf-8g-N20000-check 8 1 1 $a $(potrf 8 20000 -x); done
  echo "# smoke end $(date -u +%FT%TZ)" >> $S; exit 0
fi
# 1. registration, by number of GPUs
for g in 1 2 4 8; do one reg potrf-${g}g-N80000-nb1000 $g 1 1 D $(potrf $g 80000); done
one reg gemm-1g-N30000-nb1000 1 1 1 D $(gemm 1 30000); one reg gemm-8g-N60000-nb1000 8 1 1 D $(gemm 8 60000)
echo "# part 1 done $(date -u +%FT%TZ)" >> $S
# 2. call graphs of the kernel
CGSEC=8 one cg potrf-1g-N80000-nb1000 1 1 1 D $(potrf 1 80000)
CGSEC=8 one cg potrf-8g-N160000-nb1000 8 1 1 D $(potrf 8 160000)
CGSEC=3 CGREG=3 one cg gemm-8g-N60000-nb1000 8 1 1 D $(gemm 8 60000)
CGSEC=3 CGREG=3 one cg gemm-8g-N60000-nb1000 8 1 1 Q $(gemm 8 60000)
CGSEC=3 one cg potrf-8g-N100000-nb1000 8 1 1 D $(potrf 8 100000)
CGSEC=3 one cg potrf-8g-N100000-nb1000 8 1 1 Q $(potrf 8 100000)
CGSEC=3 CGREG=3 one cg gemm-1g-N30000-nb1000 1 1 1 D $(gemm 1 30000)
CGSEC=3 CGREG=0 one cg potrf_dtd-8g-N80000-nb1000 8 1 1 D $(dtd 8 80000)
CGSEC=3 one cg potrf_dtd-8g-N80000-nb1000 8 1 1 P $(dtd 8 80000)
echo "# part 2 done $(date -u +%FT%TZ)" >> $S
# 3. candidates
sweep stat potrf-8g-N100000-nb1000 8 4 "D U Q T" $(potrf 8 100000)
sweep stat gemm-8g-N60000-nb1000 8 4 "D U Q T" $(gemm 8 60000)
echo "# part 3a done $(date -u +%FT%TZ)" >> $S
sweep stat potrf_dtd-8g-N80000-nb1000 8 $R "D P K H W Q" $(dtd 8 80000)
sweep stat potrf_dtd-4g-N60000-nb1000 4 $R "D P" $(dtd 4 60000)
sweep stat potrf_dtd-1g-N30000-nb1000 1 $R "D P" $(dtd 1 30000)
sweep stat potrf-4g-N80000-nb1000 4 $R "D Q T" $(potrf 4 80000)
sweep stat gemm-4g-N50000-nb1000 4 $R "D Q T" $(gemm 4 50000)
sweep stat potrf-2g-N80000-nb1000 2 $R "D Q" $(potrf 2 80000)
sweep stat gemm-2g-N40000-nb1000 2 $R "D Q" $(gemm 2 40000)
sweep stat potrf-1g-N80000-nb1000 1 $R "D U Q" $(potrf 1 80000)
sweep stat gemm-1g-N30000-nb1000 1 $R "D U Q" $(gemm 1 30000)
echo "# part 3 done $(date -u +%FT%TZ)" >> $S
# 4. correctness of the candidates
for a in P K H W; do one check potrf_dtd-8g-N40000-check 8 1 1 $a $(dtd 8 40000 -x); done
one check potrf_dtd-1g-N40000-check 1 1 1 P $(dtd 1 40000 -x)
# -x runs several taskpools on the same matrix: D against R (registrations kept), twice each, and U
for a in D R U R D Q T; do one check potrf-8g-N40000-check 8 $((++nchk)) 1 $a $(potrf 8 40000 -x); done
for a in U Q T; do one check gemm-8g-N10000-check 8 1 1 $a $(gemm 8 10000 -x); done
one check potrf_dtd-8g-N40000-check 8 1 1 Q $(dtd 8 40000 -x)
echo "# end $(date -u +%FT%TZ)" >> $S
