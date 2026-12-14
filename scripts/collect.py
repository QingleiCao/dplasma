#!/usr/bin/env python3
"""Turn the Slurm job outputs in data/ into the CSV files the figures and tables read.

  correctness.csv : one row per block of runs printed by rep() in common.sh
                    (job, label, correct, suspicious, other, n)
  perf.csv        : one row per timed factorization of job 77665, section E
                    (case, build, launch, run, gflops)
  ctest.csv       : the new onecore ctests of job 77671 (build, test, passed, failed)
  hang.csv        : the getrf_qrf hang captures of job 77670 (build, runs, finished_correct, hung)

Usage: collect.py <data dir>   (writes the CSV files into that directory)
"""
import csv, re, sys
from pathlib import Path

d = Path(sys.argv[1])
rep = re.compile(r"^(\S+)\s+correct=\s*(\d+)\s+suspicious=\s*(\d+)\s+other=\s*(\d+)")
rows = []
for f in sorted(d.glob("job-*.out")):
    job = f.stem.split("-")[1]
    for line in f.read_text().splitlines():
        m = rep.match(line)
        if m:
            lab, c, s, o = m.group(1), *map(int, m.group(2, 3, 4))
            rows.append(dict(job=job, label=lab, correct=c, suspicious=s, other=o, n=c + s + o))
with open(d / "correctness.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["job", "label", "correct", "suspicious", "other", "n"])
    w.writeheader(); w.writerows(rows)

perf = []
pl = re.compile(r"^perf (\S+) (base|fixb) launch=(\d) (.*?) : (.*)$")
for line in (d / "job-77665.out").read_text().splitlines():
    m = pl.match(line)
    if m:
        prog, b, l, args, vals = m.groups()
        case = prog.replace("testing_", "") + " " + " ".join(a for a in args.split() if a not in ("-g", "0"))
        for i, v in enumerate(vals.split(), 1):
            perf.append(dict(case=case, build="master" if b == "base" else "fix", launch=int(l), run=i, gflops=float(v)))
with open(d / "perf.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["case", "build", "launch", "run", "gflops"])
    w.writeheader(); w.writerows(perf)

ct = []
for line in (d / "job-77671.out").read_text().splitlines():
    m = re.match(r"^(base|fixb) (\S+): passed=(\d+) failed=(\d+)", line)
    if m:
        ct.append(dict(build="master" if m.group(1) == "base" else "fix", test=m.group(2),
                       passed=int(m.group(3)), failed=int(m.group(4))))
with open(d / "ctest.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["build", "test", "passed", "failed"])
    w.writeheader(); w.writerows(ct)

hg = []
for line in (d / "job-77670.out").read_text().splitlines():
    m = re.match(r"^SUMMARY (base|fixb): runs=(\d+) finished_correct=(\d+) hung=(\d+)", line)
    if m:
        hg.append(dict(build="master" if m.group(1) == "base" else "fix", runs=int(m.group(2)),
                       finished_correct=int(m.group(3)), hung=int(m.group(4))))
with open(d / "hang.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["build", "runs", "finished_correct", "hung"])
    w.writeheader(); w.writerows(hg)

print(f"correctness rows {len(rows)}, perf rows {len(perf)}, ctest rows {len(ct)}, hang rows {len(hg)}")

# residuals.csv: the scaled residual ||Ax-b||/((||A|| ||x|| + ||b||) N eps) printed by testing_dgetrf_1d -x in every
# per-run log (getrf_qrf's tester prints only its verdict). label = the rep() label of the run, job = Slurm job.
res = []
rx = re.compile(r"N\.eps\) = ([0-9.eE+-]+|nan|inf|-nan)")
for jd in sorted(p for p in d.iterdir() if p.is_dir() and p.name.isdigit()):
    for f in sorted(jd.glob("*.log")):
        m = re.match(r"(.+)\.(\d+)\.log$", f.name)
        if not m:
            continue
        vals = rx.findall(f.read_text(errors="replace"))
        if vals:
            res.append(dict(job=jd.name, label=m.group(1), run=int(m.group(2)), residual=vals[-1]))
for jd in sorted((d / "trace-77684").glob("tr-*")):
    vals = rx.findall((jd / "stdout.log").read_text(errors="replace"))
    if vals:
        res.append(dict(job="77684", label=jd.name.rsplit("-", 1)[0], run=int(jd.name.rsplit("-", 1)[1]), residual=vals[-1]))
with open(d / "residuals.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["job", "label", "run", "residual"])
    w.writeheader(); w.writerows(res)
print(f"residual rows {len(res)}")
