#!/bin/bash
# usage: ctest.sh <build name>  -> logs/ctest-<name>.log
T=/home/qcao3/dplasma/build-pr178
export LD_LIBRARY_PATH=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2/lib:$LD_LIBRARY_PATH
ulimit -c 0
cd $T/b-$1 && ctest --timeout 600 > $T/logs/ctest-$1.log 2>&1
tail -12 $T/logs/ctest-$1.log
