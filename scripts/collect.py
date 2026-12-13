#!/usr/bin/env python3
"""Collect the two-GPU jobs' logs (job-177merge.sh, job-177timing.sh, job-177c.sh) into CSV files for the report.

usage: collect.py <results dir of the job> <output data dir>
writes bcd.csv (b, c, d from gdb), stats.csv (GPU traffic per run), timing.csv (timed runs),
nruns.csv (in-process repetitions), check.csv (-x runs) and sweep.csv (shape sweep), each only if the job produced such logs.
PaRSEC prints sizes in binary units (1 MB = 2^20 B), which is how they are read here.
"""
import csv, glob, os, re, sys

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
UNIT = {"B": 1, "kB": 2**10, "KB": 2**10, "MB": 2**20, "GB": 2**30, "TB": 2**40}

def size(s):
    m = re.match(r"\s*([0-9.]+)\s*([kKMGT]?B)", s)
    return float(m.group(1)) * UNIT[m.group(2)] if m else float("nan")

def write(name, rows, fields):
    if not rows: return
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"{name}: {len(rows)} rows")

# b, c, d: the gdb breakpoint line of parsec_dgemm_NN_gpu_new (one per rank; all ranks agree)
rows = []
for p in sorted(glob.glob(os.path.join(R, "gdb-*-*.log"))):
    v, cfg = re.match(r"gdb-(.+)-([AB])\.log", os.path.basename(p)).groups()
    hits = re.findall(r"tB=(?:tB@entry=)?(\d+), tC=(?:tC@entry=)?(\d+), tD=(?:tD@entry=)?(\d+), "
                      r"tP=(?:tP@entry=)?(\d+), tQ=(?:tQ@entry=)?(\d+), LOOK_AHEAD=(?:LOOK_AHEAD@entry=)?(\d+), "
                      r"nb_gpu_devices=(?:nb_gpu_devices@entry=)?(\d+)", open(p, errors="replace").read())
    if not hits: continue
    assert len(set(hits)) == 1, (p, set(hits))
    b, c, d, P, Q, la, ng = map(int, hits[0])
    rows.append(dict(variant=v, cfg=cfg, b=b, c=c, d=d, P=P, Q=Q, look_ahead=la, ngpu=ng, ranks=len(hits)))
write("bcd.csv", rows, ["variant", "cfg", "b", "c", "d", "P", "Q", "look_ahead", "ngpu", "ranks"])

# GPU traffic: the "All Devs" line of each rank's statistics table, summed over ranks
rows = []
for p in sorted(glob.glob(os.path.join(R, "*-[AB]-stats*.log"))):
    v, cfg, run = re.match(r"(.+)-([AB])-stats(\d*)\.log", os.path.basename(p)).groups()
    h2d = d2d = dout = ev = 0.0; n = 0; kern = []
    for line in open(p, errors="replace"):
        f = [x.strip() for x in line.split("|")]
        # |Dev i | kernels | % | Required | H2D(%) | D2D(%) | Required out | Transferred(%) | Evictions | name
        if line.startswith("|  Dev") and "cuda" in line:
            kern.append(int(f[2]))
        if line.startswith("|All Devs"):
            h2d += size(f[5]); d2d += size(f[6]); dout += size(f[8]); ev += float(f[9]); n += 1
    rows.append(dict(variant=v, cfg=cfg, run=int(run or 1), ranks=n, h2d_bytes=h2d, d2d_bytes=d2d,
                     d2h_bytes=dout, evictions=ev, gpu_kernels=" ".join(map(str, kern))))
write("stats.csv", rows, ["variant", "cfg", "run", "ranks", "h2d_bytes", "d2d_bytes", "d2h_bytes", "evictions", "gpu_kernels"])

# timing: first TIME(s) line of rank 0 ([****]) in each timed run
rows = []
pat = re.compile(r"\[\*\*\*\*\] TIME\(s\)\s+([0-9.]+) : dgemm.*?:\s+([0-9.]+) gflops")
for p in sorted(glob.glob(os.path.join(R, "*-[AB]-t[0-9]*.log"))):
    v, cfg, i = re.match(r"(.+)-([AB])-t(\d+)\.log", os.path.basename(p)).groups()
    txt = open(p, errors="replace").read()
    m = pat.search(txt)
    rc = re.search(r"rc=(\d+)", txt)
    rows.append(dict(variant=v, cfg=cfg, run=int(i), time_s=float(m.group(1)) if m else "",
                     gflops=float(m.group(2)) if m else "", rc=rc.group(1) if rc else ""))
write("timing.csv", rows, ["variant", "cfg", "run", "time_s", "gflops", "rc"])

# in-process repetitions (job-177c.sh): every TIME(s) line of rank 0 in each launch, run 1 = warm-up
rows = []
for p in sorted(glob.glob(os.path.join(R, "*-[ob]*-[AB]-n[0-9]*.log"))):
    m = re.match(r"(.+)-(orig|bound)-([AB])-n(\d+)\.log", os.path.basename(p))
    if not m: continue
    v, lay, cfg, i = m.groups()
    txt = open(p, errors="replace").read()
    rc = re.search(r"rc=(\d+)", txt)
    for k, t in enumerate(pat.finditer(txt), 1):
        rows.append(dict(variant=v, layout=lay, cfg=cfg, launch=int(i), run=k, time_s=float(t.group(1)),
                         gflops=float(t.group(2)), rc=rc.group(1) if rc else ""))
write("nruns.csv", rows, ["variant", "layout", "cfg", "launch", "run", "time_s", "gflops", "rc"])

# correctness of the -x runs
rows = []
for p in sorted(glob.glob(os.path.join(R, "*-[AB]-check.log"))):
    v, cfg = re.match(r"(.+)-([AB])-check\.log", os.path.basename(p)).groups()
    txt = open(p, errors="replace").read()
    rows.append(dict(variant=v, cfg=cfg, passed=txt.count("PASSED"), failed=len(re.findall(r"FAILED", txt)),
                     rc=(re.search(r"rc=(\d+)", txt) or [None, ""])[1]))
write("check.csv", rows, ["variant", "cfg", "passed", "failed", "rc"])

# shape sweep
rows = []
for p in sorted(glob.glob(os.path.join(R, "sweep-*.log"))):
    v, tag = re.match(r"sweep-(.+?)-(np\d.+)\.log", os.path.basename(p)).groups()
    txt = open(p, errors="replace").read()
    err = re.search(r"Assertion .*failed|Caught signal [0-9]+ \([A-Za-z ]+\)|Floating point exception", txt)
    rows.append(dict(variant=v, shape=tag, passed=txt.count("PASSED"), failed=txt.count("FAILED !"),
                     error=err.group(0) if err else ""))
write("sweep.csv", rows, ["variant", "shape", "passed", "failed", "error"])
