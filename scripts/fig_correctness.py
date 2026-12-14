#!/usr/bin/env python3
"""Figure: fraction of runs with a wrong result ("Solution is suspicious"), master vs fix, per configuration.
Reads data/correctness.csv and data/ctest.csv (collect.py). Measured data, no synthetic values.
Usage: fig_correctness.py <data dir> <out dir>"""
import csv, sys
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
here = Path(__file__).resolve().parent
for f in (here / "fonts").glob("*.otf"):
    font_manager.fontManager.addfont(str(f))
sys.path.insert(0, str(here))
import figtools as ft
plt.style.use(here / "paper.mplstyle")
C_MASTER, C_FIX = "#D55E00", "#0072B2"   # same two colours in every figure of the report

d, out = Path(sys.argv[1]), Path(sys.argv[2])
agg = defaultdict(lambda: [0, 0, 0])      # (job, label) -> [suspicious, other, n]
for r in csv.DictReader(open(d / "correctness.csv")):
    a = agg[(r["job"], r["label"])]
    a[0] += int(r["suspicious"]); a[1] += int(r["other"]); a[2] += int(r["n"])
def tot(job, prefix):
    s = o = n = 0
    for (j, l), (ss, oo, nn) in agg.items():
        if j == job and (l == prefix or (prefix.endswith("*") and l.startswith(prefix[:-1]))):
            s += ss; o += oo; n += nn
    return s, o, n
ct = {(r["build"], r["test"]): (int(r["failed"]), int(r["passed"]) + int(r["failed"])) for r in csv.DictReader(open(d / "ctest.csv"))}

# (group, label, job, master label, fix label)
CFG = [
    ("threads share a core", "getrf_1d, $N$=20, 4 threads on 1 core", "77665", "C-base-1d-onecore", "C-fixb-1d-onecore"),
    ("threads share a core", "getrf_qrf, $N$=20, 4 threads on 1 core", "77665", "C-base-qrf-onecore", "C-fixb-qrf-onecore"),
    ("threads share a core", "getrf_1d, $N$=378, 4 threads on 1 core", "77665", "C-base-1d-CI-onecore", "C-fixb-1d-CI-onecore"),
    ("threads share a core", "getrf_qrf, $N$=378, 4 threads on 1 core", "77665", "C-base-qrf-CI-onecore", "C-fixb-qrf-CI-onecore"),
    ("threads share a core", "getrf_1d LAPACK layout (reclap), $N$=378, 1 core", "77665", "B-dly-lap-CI-onecore", "B-fixdly-lap-CI-onecore"),
    ("threads share a core", "dgetrf_1d_mpi as in CI, 4 ranks on 16 CPUs", "77672", "mpi16-base-1d-r*", "mpi16-fixb-1d-r*"),
    ("own cores, helpers delayed", "getrf_1d, $N$=378, 2 ms helper delay", "77665", "A-dly-delay2ms", "A-fixdly-delay2ms"),
    ("own cores, helpers delayed", "getrf_qrf, $N$=378, 2 ms helper delay", "77665", "A-dly-qrf-delay2ms", "A-fixdly-qrf-delay2ms"),
    ("controls", "getrf_1d, $N$=378, own cores, no delay", "77665", "A-dly-delay0", "A-fixdly-delay0"),
    ("controls", "dgetrf_1d_mpi, 4 ranks on 28 CPUs", "77665", "C-base-1d-mpi-shared", "C-fixb-1d-mpi-shared"),
    ("controls", "dgetrf_1d_mpi, 4 ranks on own cores", "77665", "C-base-1d-mpi-ownCores", "C-fixb-1d-mpi-ownCores"),
]
rows = []
for g, lab, job, lm, lf in CFG:
    sm, om, nm = tot(job, lm); sf, of, nf = tot(job, lf)
    assert om == 0 and of == 0 and nm > 0 and nf > 0, (lab, om, of, nm, nf)
    rows.append((g, lab, sm, nm, sf, nf))
for t, nice in (("dplasma_dgetrf_1d_onecore_shm", "new ctest dgetrf_1d_onecore_shm"),
                ("dplasma_dgetrf_qrf_onecore_shm", "new ctest dgetrf_qrf_onecore_shm")):
    (fm, nm), (ff, nf) = ct[("master", t)], ct[("fix", t)]
    rows.append(("new regression tests (failed runs)", nice, fm, nm, ff, nf))

fig, ax = plt.subplots(figsize=(6.5, 4.6))
h = 0.36; y = 0.0; yt, yl, seps, groups = [], [], [], []
prev = None
for g, lab, sm, nm, sf, nf in rows:
    if g != prev:
        if prev is not None:
            y += 0.85; seps.append(y - 0.62)
        groups.append((y, g)); prev = g
    ax.barh(y - h / 2, sm / nm, height=h, color=C_MASTER, label="master 93f94d24" if y == 0 else None)
    ax.barh(y + h / 2, sf / nf, height=h, color=C_FIX, hatch="////", edgecolor="white", linewidth=0,
            label="fix f409652f" if y == 0 else None)
    ax.text(sm / nm + 0.012, y - h / 2, f"{sm}/{nm}", va="center", fontsize=6.5, color=C_MASTER)
    ax.text(sf / nf + 0.012, y + h / 2, f"{sf}/{nf}", va="center", fontsize=6.5, color=C_FIX)
    yt.append(y); yl.append(lab); y += 1.0
for s in seps:
    ax.axhline(s, color="0.75", lw=0.5)
for gy, g in groups:
    ax.text(-0.02, gy - 0.5, g, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=7, fontstyle="italic", color="0.3")
ax.set_yticks(yt, yl); ax.invert_yaxis()
ax.set_xlim(0, 1.12); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
ax.set_xlabel("runs with a wrong result (“Solution is suspicious”); counts: wrong/total")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
ft.save(fig, str(out / "fig_correctness"))
print("wrote", out / "fig_correctness.pdf")
