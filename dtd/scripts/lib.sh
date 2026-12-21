# Shared by f1.sh, f2.sh, f3.sh (guyot, eight A100s). Each script sets TAG and the arms:
#   TD[arm] = tests directory of the build, ENVV[arm] = environment of the arm, NC[arm] = cores.
# Every run preloads build-parsec-bump/proto/cudahook.so with CUDAHOOK_LOG only: it times cudaHostRegister
# and cudaHostUnregister and changes nothing.
source /home/qcao3/dplasma/build-fix/common.sh
L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv
BP=/home/qcao3/dplasma/build-parsec-bump; SH=/home/qcao3/dplasma/build-jdf-shape; HOOK=$BP/proto/cudahook.so
ALLOC=$CUDA_VISIBLE_DEVICES; IFS=, read -r -a G <<< "$ALLOC"
gl() { local IFS=,; echo "${G[*]:0:$1}"; }
{ echo "# job $SLURM_JOB_ID host $(hostname) start $(date -u +%FT%TZ) cores $(ncores) CUDA_VISIBLE_DEVICES=$ALLOC"
  nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader | tr '\n' ';'; echo; } >> $S
[ ${#G[@]} -ge 8 ] || { echo "fewer than 8 GPUs allocated, stop" >> $S; exit 1; }
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
EV=instructions:u,cycles:u,instructions:k,cycles:k,task-clock,context-switches
[ -f $CSV ] || echo "phase,config,ngpu,rep,pos,arm,time_s,gflops,rc,wall_s,busy_before,correct_lines,bad_lines" > $CSV
# one <phase> <config> <ngpu> <rep> <pos> <arm> <command with @A@ for the tests directory and @C@ for the cores>
one() { local ph=$1 cf=$2 ng=$3 rep=$4 pos=$5 a=$6; shift 6; local pre=$L/$cf-$ph-$a-r$rep; local cmd="${*//@A@/${TD[$a]}}"; cmd="${cmd//@C@/-c ${NC[$a]:-16}}"
  export CUDA_VISIBLE_DEVICES=$(gl $ng)
  local wrap=""; [ $ph = stat ] && wrap="perf stat -x, -e $EV -o $pre.stat --"
  local ld=$(busy)
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -lms 100 -i $CUDA_VISIBLE_DEVICES > $pre.smi 2>/dev/null & local smi=$!
  local t0=$(date +%s.%N) rc
  timeout -s KILL 1200 env LD_PRELOAD=$HOOK CUDAHOOK_LOG=$pre.hook ${ENVV[$a]} $wrap $cmd > $pre.log 2>&1; rc=$?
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
# suite <label> <build directory> [VAR=value ...]: the GPU tests of ctest on two GPUs
suite() { local lab=$1 b=$2; shift 2; export CUDA_VISIBLE_DEVICES=$(gl 2)
  ( cd $b && env "$@" timeout -k 30 3600 ctest --timeout 600 --output-on-failure -R "cuda|gpu" > $L/ctest-$lab.log 2>&1
    echo "ctest $lab rc=$? | $(grep -oE '[0-9]+% tests passed.*' $L/ctest-$lab.log) | $(grep -oE 'Total Test time.*' $L/ctest-$lab.log) | $(date -u +%T)" >> $S
    cp Testing/Temporary/LastTest.log $L/ctest-$lab.LastTest.log 2>/dev/null ); }
C="@C@"; ST="-- --mca device_show_statistics 1"
potrf() { echo "@A@/testing_dpotrf $C -g $1 -N $2 -t ${NB:-1000} $3 $ST"; }
gemm()  { echo "@A@/testing_dgemm $C -g $1 -M $2 -N $2 -K $2 -t ${NB:-1000} $3 $ST"; }
dtd()   { echo "@A@/testing_dpotrf_dtd $C -g $1 -N $2 -t ${NB:-1000} $3 $ST"; }
