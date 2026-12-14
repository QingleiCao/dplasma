#!/usr/bin/env python3
"""Figure: GFlop/s of every timed factorization, master vs fix (job 77665, section E: caffeine, one rank,
12 threads on own cores, 3 alternating launches x 5 factorizations). The first factorization of each launch
is a warm-up and is drawn hollow; medians use runs 2-5. Measured data only.
Usage: fig_perf.py <data dir> <out dir>"""
import csv, statistics as st, sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
here = Path(__file__).resolve().parent
for f in (here / "fonts").glob("*.otf"):
    font_manager.fontManager.addfont(str(f))
sys.path.insert(0, str(here))
import figtools as ft
plt.style.use(here / "paper.mplstyle")
C_MASTER, C_FIX = "#D55E00", "#0072B2"

d, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = list(csv.DictReader(open(d / "perf.csv")))
cases = []
for r in rows:
    if r["case"] not in cases:
        cases.append(r["case"])
nice = {c: c.replace("dgetrf_", "getrf_").replace(" -N ", ", $N$=").replace(" -t ", ", $nb$=")
              .replace(" -i ", ", $ib$=").replace(" -c 12", "") for c in cases}
fig, axes = plt.subplots(1, len(cases), figsize=(6.5, 2.1))
for ax, c in zip(axes, cases):
    for k, (b, col, mk) in enumerate((("master", C_MASTER, "o"), ("fix", C_FIX, "s"))):
        sel = [r for r in rows if r["case"] == c and r["build"] == b]
        warm = [float(r["gflops"]) for r in sel if r["run"] == "1"]
        main = [(int(r["launch"]), float(r["gflops"])) for r in sel if r["run"] != "1"]
        x0 = k
        for L, v in main:
            ax.plot(x0 + (L - 2) * 0.12, v, mk, color=col, ms=3.2, alpha=0.85)
        for i, v in enumerate(warm):
            ax.plot(x0 + (i - 1) * 0.12, v, mk, mfc="none", color=col, ms=3.2, alpha=0.6)
        med = st.median(v for _, v in main)
        ax.plot([x0 - 0.3, x0 + 0.3], [med, med], color=col, lw=1.4)
        ax.text(x0 + 0.33, med, f"{med:.1f}", ha="left", va="center", fontsize=6.5, color=col)
    mm = st.median(float(r["gflops"]) for r in rows if r["case"] == c and r["build"] == "master" and r["run"] != "1")
    mf = st.median(float(r["gflops"]) for r in rows if r["case"] == c and r["build"] == "fix" and r["run"] != "1")
    ax.set_title(f"{nice[c]}\nfix/master = {mf / mm:.3f}", fontsize=7)
    ax.set_xticks([0, 1], ["master", "fix"]); ax.set_xlim(-0.6, 1.6)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("GFlop/s")
ft.panel_labels(axes, style="ieee", x=-0.25, y=1.14)
fig.tight_layout(w_pad=1.2)
ft.save(fig, str(out / "fig_perf"))
print("wrote", out / "fig_perf.pdf")
