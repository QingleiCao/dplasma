#!/bin/bash
# ptests.sh <base|head>: PaRSEC's own test programs (not in the default target)
source /home/qcao3/review-pr191.Ug8qSY/env.sh; cd $R/b-$1-Release; ninja -k 0 -j 16 parsec_build_tests > $R/r6/ptests-$1.log 2>&1; echo "ptests $1 rc=$? $(hostname) $(date -u +%T)" >> $R/r6/ptests.txt
