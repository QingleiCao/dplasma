#!/usr/bin/env python3
"""LaTeX tables of the report, from the CSV files made by collect.py and trace.py.
  tab_residuals.tex : scaled residuals of getrf_1d / getrf_qrf runs that print them (-x -v=5)
  tab_trace.tex     : per-panel timing (job 77684)
  tab_perf.tex      : GFlop/s, master vs fix (job 77665, section E)
Usage: tables.py <data dir> <out dir>"""
import csv, statistics as st, sys
from collections import defaultdict
from pathlib import Path

d, out = Path(sys.argv[1]), Path(sys.argv[2])

def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"

# ---------------------------------------------------------------- residuals
res = defaultdict(list)
for r in csv.DictReader(open(d / "residuals.csv")):
    res[(r["job"], r["label"])].append(float(r["residual"]))
def pool(job, labels):
    v = []
    for l in labels:
        v += res.get((job, l), [])
    return v
RES = [  # description, job, master labels, fix labels
    ("getrf\\_1d, 4 threads on 1 core", "77665", ["C-base-1d-CI-onecore"], ["C-fixb-1d-CI-onecore"]),
    ("getrf\\_1d, LAPACK layout, 4 threads on 1 core", "77665", ["B-dly-lap-CI-onecore"], ["B-fixdly-lap-CI-onecore"]),
    ("getrf\\_1d, own cores, 2\\,ms helper delay", "77665", ["A-dly-delay2ms"], ["A-fixdly-delay2ms"]),
    ("getrf\\_1d, own cores, no delay", "77665", ["A-dly-delay0"], ["A-fixdly-delay0"]),
    ("dgetrf\\_1d\\_mpi as in CI, 4 ranks on 16 CPUs$^\\dagger$", "77672",
     [f"mpi16-base-1d-r{i}" for i in range(1, 7)], ["mpi16-fixb-1d-r10"]),
    ("dgetrf\\_1d\\_mpi, 4 ranks on 28 CPUs", "77665", ["C-base-1d-mpi-shared"], ["C-fixb-1d-mpi-shared"]),
    ("getrf\\_1d, $N$=20, \\code{bind\\_map 0,0,0,0}", "77666", ["inline-base-1d"], ["inline-fixb-1d"]),
    ("getrf\\_qrf, $N$=20, \\code{bind\\_map 0,0,0,0}", "77666", ["inline-base-qrf"], ["inline-fixb-qrf"]),
]
L = ["\\begin{tabular}{@{}lrlrl@{}}", "\\toprule",
     " & \\multicolumn{2}{c}{master \\code{93f94d24}} & \\multicolumn{2}{c}{fix \\code{f409652f}}\\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
     "Configuration ($N$=378, $nb$=19 unless noted) & wrong/runs & residual & wrong/runs & residual\\\\", "\\midrule"]
for desc, job, lm, lf in RES:
    vm, vf = pool(job, lm), pool(job, lf)
    def cell(v):
        bad = [x for x in v if not x <= 60]; good = sorted(set(x for x in v if x <= 60))
        parts = []
        if good:
            parts.append(", ".join(f"{g:.6e}".replace("e-0", "e-") for g in good))
        if bad:
            parts.append(f"{sci(min(bad))}--{sci(max(bad))}" if len(bad) > 1 else sci(bad[0]))
        return f"{len(bad)}/{len(v)}", "; ".join(parts)
    a, b = cell(vm); c, e = cell(vf)
    L.append(f"{desc} & {a} & {b} & {c} & {e}\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(out / "tab_residuals.tex").write_text("\n".join(L) + "\n")

# ---------------------------------------------------------------- trace
tr = [r for r in csv.DictReader(open(d / "trace_panels.csv")) if int(r["thcnt"]) > 1]
CF = [("1d-one-378", "getrf\\_1d", "1 core, $N$=378"), ("qrf-one-378", "getrf\\_qrf", "1 core, $N$=378"),
      ("1d-own-378", "getrf\\_1d", "own cores, $N$=378"), ("qrf-own-378", "getrf\\_qrf", "own cores, $N$=378"),
      ("1d-own-4000", "getrf\\_1d", "own cores, $N$=4000")]
def us(x):
    x = x / 1e3
    if abs(x) >= 1000:
        return f"{x / 1e3:.1f}\\,ms"
    return f"{x:.1f}\\,\\textmu s" if abs(x) < 100 else f"{x:.0f}\\,\\textmu s"
L = ["\\begin{tabular}{@{}llrrrrrrr@{}}", "\\toprule",
     " & & & \\multicolumn{3}{c}{master: last write $-$ return} & \\multicolumn{3}{c}{fix: wait in the barrier}\\\\",
     "\\cmidrule(lr){4-6}\\cmidrule(l){7-9}",
     "Algorithm & Threads & panels & $>0$ & median & max & median & max & share\\\\", "\\midrule"]
for cfg, alg, thr in CF:
    m = [int(r["late_ns"]) for r in tr if r["cfg"] == cfg and r["build"] == "master"]
    f = [r for r in tr if r["cfg"] == cfg and r["build"] == "fix"]
    w = [int(r["wait0_ns"]) for r in f]
    share = 100 * sum(w) / sum(int(r["panel_ns"]) for r in f)
    assert all(int(r["late_ns"]) <= 0 for r in f)
    L.append(f"{alg} & {thr} & {len(m)} & {sum(x > 0 for x in m)} & {us(st.median(m))} & {us(max(m))} & "
             f"{us(st.median(w))} & {us(max(w))} & {share:.2f}\\,\\%\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(out / "tab_trace.tex").write_text("\n".join(L) + "\n")

# ---------------------------------------------------------------- perf
pf = list(csv.DictReader(open(d / "perf.csv")))
cases = list(dict.fromkeys(r["case"] for r in pf))
L = ["\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
     "Case (12 threads, 1 rank) & \\multicolumn{2}{c}{master GFlop/s} & \\multicolumn{2}{c}{fix GFlop/s} & fix/master\\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", " & median & min--max & median & min--max & (medians)\\\\", "\\midrule"]
for c in cases:
    vm = [float(r["gflops"]) for r in pf if r["case"] == c and r["build"] == "master" and r["run"] != "1"]
    vf = [float(r["gflops"]) for r in pf if r["case"] == c and r["build"] == "fix" and r["run"] != "1"]
    name = (c.replace("dgetrf_", "getrf\\_").replace(" -N ", ", $N$=").replace(" -t ", ", $nb$=")
             .replace(" -i ", ", $ib$=").replace(" -c 12", ""))
    L.append(f"{name} & {st.median(vm):.1f} & {min(vm):.1f}--{max(vm):.1f} & {st.median(vf):.1f} & "
             f"{min(vf):.1f}--{max(vf):.1f} & {st.median(vf) / st.median(vm):.3f}\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(out / "tab_perf.tex").write_text("\n".join(L) + "\n")
print("wrote tab_residuals.tex tab_trace.tex tab_perf.tex")
