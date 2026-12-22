# Revision 6 of the report of ICLDisco/dplasma#191: base = b32ababb + PaRSEC 301bae27, head = 4cbc8396 + PaRSEC e444c780 (Release, s;d;c;z).
R=/home/qcao3/review-pr191.Ug8qSY; O=$R/r6/$TAG; mkdir -p $O; CSV=$R/r6/$TAG.csv; S=$O/summary.txt
ulimit -c 0; export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH; unset UCX_NET_DEVICES SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU
ncores() { python3 -I -c 'import os
t=lambda c,f: open(f"/sys/devices/system/cpu/cpu{c}/topology/{f}").read().strip()
print(len({(t(c,"physical_package_id"),t(c,"core_id")) for c in os.sched_getaffinity(0)}))'; }
one_node() { local v; for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
  export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe; }
[ -f $CSV ] || echo "tag,node,config,build,rep,time_s,gflops,rc,load,correct,bad" > $CSV
onerun() { local cf=$1 v=$2 rep=$3 to=$4; shift 4; local log=$O/$cf-$v-r$rep.log ld=$(cut -d' ' -f1 /proc/loadavg)
  timeout -s KILL $to bash -c "${*//@B@/$R/b-$v-Release/tests}" > $log 2>&1 < /dev/null; local rc=$?
  local tm=$(grep -a 'TIME(s)' $log | grep -a -m1 gflops | grep -oE 'TIME\(s\) +[0-9.]+' | awk '{print $2}') gf=$(grep -a -oE '[0-9.]+ gflops' $log | head -1 | awk '{print $1}')
  echo "$TAG,$(hostname -s),$cf,$v,$rep,$tm,$gf,$rc,$ld,$(grep -aciE 'is CORRECT|PASSED' $log),$(grep -aciE 'suspicious|incorrect|is WRONG|FAILED|abort' $log)" >> $CSV; }
# ab <config> <reps> <timeout> <cmd>: interleaved, the order alternates per repetition; rep 0 is a warm-up that the analysis drops
ab() { local cf=$1 n=$2 to=$3 rep v o; shift 3; for rep in $(seq 0 $n); do (( rep % 2 )) && o="base head" || o="head base"; for v in $o; do onerun $cf $v $rep $to "$@"; done; done; }
chk() { local cf=$1 to=$2 v; shift 2; for v in base head; do onerun $cf-x $v 1 $to "$* "; done; }
start() { echo "# $TAG job $SLURM_JOB_ID host $(hostname) $(date -u +%FT%TZ) cores $(ncores) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $S; }
fin() { echo "# $TAG job $SLURM_JOB_ID end $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $S; }
