#!/bin/bash
# withsample.sh <prefix> <command...>: run the command while netsample.py records the byte counters of this node in
# <prefix>.<host>.<pid> (one sampler per rank; they read the same counters, one file per node is enough).
p=$1; shift
/usr/bin/python3 -I "$(dirname "$0")/netsample.py" $p.$(hostname -s).$$ &
s=$!
sleep 0.3
"$@"; rc=$?
sleep 0.3; kill $s 2>/dev/null
exit $rc
