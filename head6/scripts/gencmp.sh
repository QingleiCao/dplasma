#!/bin/bash
R=/home/qcao3/review-pr191.Ug8qSY; T=/home/qcao3/dplasma/build-jdf-shape/tools; mkdir -p $R/r6/gencmp; cd $R/r6/gencmp; rm -f part-*
comm -12 <(ls $R/b-upd-gen/src | grep '\.c$' | sort) <(ls $R/b-pre-Release/src | grep '\.c$' | sort) | shuf --random-source=<(yes) > files.txt; split -n r/14 -d files.txt part-l
for l in part-l*; do (python3 $T/gencmp.py $R/b-upd-gen/src $R/b-pre-Release/src $(cat $l) > part-o${l#part-l} 2>&1; echo "rc=$?" >> part-o${l#part-l}) & done; wait
python3 -I - <<'P' > $R/r6/gencmp.txt
import glob, re, collections
c = collections.Counter()
for p in sorted(glob.glob('part-o*')):
    for l in open(p):
        m = re.match(r'(\s*(?:[^:]|:(?! \d+$))+)(?::)? (\d+)$', l.rstrip()) or re.match(r'(rc)=(\d+)', l)
        if m and 'files with renumbered' not in l: c[m.group(1).strip()] += int(m.group(2))
for k, v in sorted(c.items()): print(f"{k}: {v}")
P
