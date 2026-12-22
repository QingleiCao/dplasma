#!/bin/bash
# gen.sh: the C files that parsec-ptgpp generates for the first commit alone (ef753dd7), to compare with those of the third (b55845b7: same PaRSEC, dependencies as shapes)
source /home/qcao3/review-pr191.Ug8qSY/env.sh; B=$R/b-upd-gen; mkdir -p $B; cd $B
cmake -G Ninja $R/src-upd -DCMAKE_BUILD_TYPE=Release "-DDPLASMA_PRECISIONS=s;d;c;z" -DBUILD_SHARED_LIBS=OFF -DDPLASMA_FORCE_INTERNAL_PARSEC=ON -DDPLASMA_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_CUDA=ON -DDPLASMA_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF "-DCMAKE_CUDA_ARCHITECTURES=70;80" > $R/r6/gen-conf.log 2>&1 || exit 1
ninja -t targets all | grep -oE '^src/[a-zA-Z0-9_]+\.c:' | tr -d : | sort -u > $R/r6/gen-targets.txt
ninja -k 0 -j 16 $(cat $R/r6/gen-targets.txt) > $R/r6/gen-build.log 2>&1; echo "gen rc=$? files $(ls src/*.c | wc -l) deprecated $(grep -c deprecated $R/r6/gen-build.log)" > $R/r6/gen.txt
