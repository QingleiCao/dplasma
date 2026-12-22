#!/bin/bash
source /home/qcao3/review-pr191.Ug8qSY/env.sh; v=$1; bt=$2; tag=$3; shift 3; cd $R/b-$v-$bt; o=$R/logs/ctest-$v-$bt-$tag.log
timeout -k 30 1500 ctest "$@" --timeout 200 --output-on-failure > $o 2>&1; rc=$?
echo "ctest $v $bt $tag host=$(hostname) rc=$rc | $(grep -E 'tests passed' $o) | $(grep 'Total Test time' $o) | $(date -u +%T)" >> $S; sed -n '/The following tests FAILED/,$p' $o | head -30 >> $S; cp Testing/Temporary/LastTest.log $R/logs/LastTest-$v-$bt-$tag.log
