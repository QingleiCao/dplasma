#!/bin/bash
#SBATCH -p shared -N2 --ntasks-per-node=2 -c 8 --mem=40G -t 01:30:00 -J bump-slow
#SBATCH -o /home/qcao3/dplasma/build-parsec-bump/logs/slow-%j.out
# Why is dgemm on four ranks (two nodes, 1 GbE) slower with the new PaRSEC (-3.2% in the report of #191, -4.6% "with shapes" later)?
# Four arms, the same command: O = old PaRSEC (301bae27), N = new PaRSEC (505a6312), S = new PaRSEC + JDF shapes,
# C = control: the binary of N again, through another path. Order per repetition: a Williams design (every arm once in every
# position, and once after every other arm), repeated. Recorded per run: GFlop/s, and the bytes each node sent and received.
# Phase 2 repeats a few runs with a 50 ms sampler of the byte counters on both nodes, for the throughput over time.
# usage: sbatch -w a00,caffeine slow.sh
source /home/qcao3/dplasma/build-parsec-bump/common.sh
TAG=slow; L=$T/logs/$TAG; mkdir -p $L; S=$L/summary.txt; CSV=$T/logs/$TAG.csv
declare -A DIR=([O]=$T/cuda-before [N]=$T/cuda-after [S]=/home/qcao3/dplasma/build-jdf-shape/cuda-after [C]=/home/qcao3/dplasma/build-jdf-shape/cuda-before)
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm,tcp OMPI_MCA_btl_tcp_if_include=10.0.0.0/24
echo "# job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST start $(date -u +%FT%TZ)" >> $S
for a in O N S C; do echo "# arm $a = $(readlink -f ${DIR[$a]}) $(md5sum < ${DIR[$a]}/tests/testing_dgemm | cut -c1-12)" >> $S; done
R4="mpiexec --map-by ppr:2:node:PE=4 --bind-to core"; NB="mpiexec --map-by ppr:1:node --bind-to none"
$R4 --report-bindings hostname >> $S 2>&1
[ -f $CSV ] || echo "phase,config,rep,pos,arm,time_s,gflops,rc,wall_s,busy_before,a00_rx,a00_tx,caf_rx,caf_tx" > $CSV
net() { $NB $T/netbytes.sh 2>/dev/null | sort | awk '{printf "%s %s ", $2, $3}'; }
# one <phase> <config> <rep> <pos> <arm> <sample 0|1> <tester and options>
one() { local ph=$1 cf=$2 rep=$3 pos=$4 a=$5 smp=$6; shift 6; local log=$L/$cf-$ph-$a-r$rep.log ld=$(busy) spid=
  [ $smp = 1 ] && { $NB $T/netsample.sh $L/$cf-$ph-$a-r$rep.net & spid=$!; sleep 1; }
  local n0=($(net)) t0=$(date +%s.%N)
  timeout -s KILL 600 $R4 ${DIR[$a]}/tests/$* > $log 2>&1; local rc=$?
  local wall=$(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1f", b-a}') n1=($(net))
  [ -n "$spid" ] && { sleep 1; kill $spid; wait $spid 2>/dev/null; }
  local tm=$(grep -a -m1 'TIME(s)' $log | awk '{print $3}') gf=$(grep -a -m1 'TIME(s)' $log | grep -oE '[0-9.]+ gflops' | head -1 | awk '{print $1}')
  echo "$ph,$cf,$rep,$pos,$a,$tm,$gf,$rc,$wall,$ld,$((n1[0]-n0[0])),$((n1[1]-n0[1])),$((n1[2]-n0[2])),$((n1[3]-n0[3]))" >> $CSV; }
W=("O N C S" "N S O C" "S C N O" "C O S N")   # Williams design for four arms
GEMM="testing_dgemm -P 2 -c 4 -g 0 -M 10000 -N 10000 -K 10000 -t 320"
for rep in $(seq 1 ${REPS:-16}); do pos=0; for a in ${W[$(( (rep-1) % 4 ))]}; do pos=$((pos+1)); one timed gemm-4r-N10000-nb320 $rep $pos $a 0 $GEMM; done; done
echo "# phase 1 done $(date -u +%T)" >> $S
for rep in 1 2 3 4; do pos=0; for a in ${W[$(( (rep-1) % 4 ))]}; do pos=$((pos+1)); one sampled gemm-4r-N10000-nb320 $rep $pos $a 1 $GEMM; done; done
echo "# phase 2 done $(date -u +%T)" >> $S
# the same product with nothing to send between the nodes' halves that the network limits: smaller tiles, and potrf as a second kernel
for rep in $(seq 1 8); do pos=0; for a in ${W[$(( (rep-1) % 4 ))]}; do pos=$((pos+1)); one timed potrf-4r-N12000-nb320 $rep $pos $a 0 testing_dpotrf -P 2 -c 4 -g 0 -N 12000 -t 320; done; done
echo "# end $(date -u +%FT%TZ)" >> $S
