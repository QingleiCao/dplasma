#!/usr/bin/env python3
"""Per-panel timing from the test-only timestamps of job 77684 (builds trbase = master + timestamps,
trfix = fix + timestamps; see scripts/add_trace.py). Each thread of a panel call writes one record
"key thidx thcnt t_enter t_join t_return" (ns, CLOCK_MONOTONIC):
  t_join   = the thread has finished writing its part of the panel
  t_return = the thread returns from CORE_zgetrf_rectil (master: = t_join; fix: after the closing barrier)
Per panel this writes one row of trace_panels.csv:
  late_ns   = max over helpers of t_join  -  t_return of thread 0
              (> 0: a helper still writes the panel after thread 0 returned, i.e. after the panel was
               released to the GEMM/TRSM tasks; this is the race window on master)
  spread_ns = max over helpers of t_join  -  t_join of thread 0   (same quantity measured from thread 0's
              own work; on the fix this is what thread 0 waits for)
  wait0_ns  = t_return - t_join of thread 0   (time thread 0 spends in the closing barrier; 0 on master)
  panel_ns  = t_return of thread 0  -  first t_enter of the panel
Usage: trace.py <results dir of job 77684> <out csv>"""
import csv, re, sys
from collections import defaultdict
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
rows, bad = [], 0
for d in sorted(src.glob("tr-*")):
    m = re.match(r"tr-(.+)-(trbase|trfix)-(\d+)$", d.name)
    cfg, b, launch = m.group(1), "master" if m.group(2) == "trbase" else "fix", int(m.group(3))
    ok = re.search(r"Solution (with b )?is (\w+)", (d / "stdout.log").read_text())
    verdict = ok.group(2) if ok else "none"
    panels = defaultdict(list)
    for f in d.glob("trace.*.txt"):
        for line in f.read_text().split("\n"):
            if line:
                k, i, n, te, tj, tr = line.split()
                panels[k].append((int(i), int(n), int(te), int(tj), int(tr)))
    for k, recs in panels.items():
        n = recs[0][1]
        if sorted(r[0] for r in recs) != list(range(n)) or any(r[1] != n for r in recs):
            bad += 1; continue                      # incomplete or repeated panel: count and skip
        t0 = next(r for r in recs if r[0] == 0)
        helpers = [r for r in recs if r[0] != 0]
        hj = max(r[3] for r in helpers) if helpers else t0[3]
        rows.append(dict(cfg=cfg, build=b, launch=launch, verdict=verdict, key=k, thcnt=n,
                         late_ns=hj - t0[4], spread_ns=hj - t0[3], wait0_ns=t0[4] - t0[3],
                         panel_ns=t0[4] - min(r[2] for r in recs)))
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} panels, {bad} skipped (incomplete)")
