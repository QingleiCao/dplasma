#!/bin/bash
#SBATCH -p shared -w guyot -N 1 --ntasks=2 --ntasks-per-socket=1 --cpus-per-task=64 -t 00:20:00 -J pr10-ibcheck -o ibcheck-%j.out
ulimit -c 0
export LD_LIBRARY_PATH=$MKLROOT/lib:$LD_LIBRARY_PATH
OSU=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/osu-micro-benchmarks-7.5-ytr3punov6lm7gec5v6wpixrzhhanzcn/libexec/osu-micro-benchmarks/mpi/pt2pt
B="${BENCH_DIR:?set BENCH_DIR to the benchmark directory}"
L="-np 2 --map-by ppr:1:package:PE=32 --bind-to core"
IB="-x UCX_TLS=self,rc_x -x UCX_NET_DEVICES=mlx5_5:1 --mca pml ucx"
SHM="-x UCX_TLS=self,sm --mca pml ucx"
for t in IB SHM; do echo "== $t osu_bw / osu_bibw (MB/s)"
  mpiexec $L ${!t} $OSU/osu_bw -m 4194304:4194304 2>&1 | grep -avE "munge|psec|PMIx|component|^Host:|^Framework|^Component|^----|means that|used on your|that the|^\s*$" | tail -3
  mpiexec $L ${!t} $OSU/osu_bibw -m 4194304:4194304 2>&1 | grep -avE "munge|psec|PMIx|component|^Host:|^Framework|^Component|^----|means that|used on your|that the|^\s*$" | tail -3
  mpiexec $L ${!t} $OSU/osu_latency -m 8:8 2>&1 | grep -avE "munge|psec|PMIx|component|^Host:|^Framework|^Component|^----|means that|used on your|that the|^\s*$" | tail -3
done
echo "== IB transport selection, small dsyrk"
mpiexec $L $IB -x UCX_LOG_LEVEL=info --report-bindings $B/build-pr/tests/testing_dsyrk -P 1 -c 32 -M 4000 -N 4000 -K 4000 -t 320 -u L 2>&1 | grep -aE "bound|TIME|ep_cfg|rc_mlx5|sm|cma|rror" | cut -c1-220 | sort | uniq -c | head -30
echo "== IB counters during a full-size run (port_xmit_data is in 4-byte words)"
c=/sys/class/infiniband/mlx5_5/ports/1/counters; x0=$(cat $c/port_xmit_data); r0=$(cat $c/port_rcv_data)
mpiexec $L $IB $B/build-pr/tests/testing_dsyrk -P 1 -c 32 -M 20000 -N 20000 -K 20000 -t 320 -u L 2>&1 | grep -aE "TIME|rror"
echo "xmit_GB=$(( ($(cat $c/port_xmit_data)-x0)*4/1000000000 )) rcv_GB=$(( ($(cat $c/port_rcv_data)-r0)*4/1000000000 ))"
