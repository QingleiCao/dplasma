R=/home/qcao3/review-pr191.Ug8qSY
ulimit -c 0; export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH; unset UCX_NET_DEVICES SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU
for v in $(env | grep -oE '^(SLURM|PMIX|PMI|OMPI_MCA_ess|PRTE)[A-Za-z0-9_]*'); do unset $v; done
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe PARSEC_MCA_device_cuda_enabled=0
S=$R/logs/summary.txt; X=$R/logs/extras; mkdir -p $X; M="mpiexec --bind-to none --oversubscribe -n"
run() { local v=$1 name=$2; shift 2; local cmd="${*//@B@/$R/b-$v-Release}"; timeout -s KILL 90 bash -c "$cmd" < /dev/null > $X/$v-$name.log 2>&1; local rc=$?
  echo "$v,$name,$rc,$(grep -aciE 'is CORRECT|PASSED|SUCCESS' $X/$v-$name.log),$(grep -aciE 'suspicious|incorrect|is WRONG|FAILED|assert|abort|Segmentation' $X/$v-$name.log)" >> $R/logs/extras-$v-$SET.csv; }
