#!/usr/bin/env python3
"""Figure: measured per-panel timing of the multi-threaded panel (job 77684, histamine0, one rank).
(a) master: signed time from thread 0's return (the panel is released to its successors) to the moment the
    last helper thread stops writing. Positive values are the race window.
(b) fix: time thread 0 spends in the new closing barrier.
Reads data/trace_panels.csv (trace.py). Panels with a single thread are excluded (no helper).
getrf_1d and getrf_qrf are pooled per configuration (their distributions agree; see the report's table).
Usage: fig_trace.py <data dir> <out dir>"""
import csv, sys
from pathlib import Path
import numpy as np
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
rows = [r for r in csv.DictReader(open(d / "trace_panels.csv")) if int(r["thcnt"]) > 1]
CFG = [  # (label, cfg names pooled, linestyle, marker)
    ("4 threads on 1 core, $N$=378", ("1d-one-378", "qrf-one-378"), "-", "o"),
    ("own cores, $N$=378", ("1d-own-378", "qrf-own-378"), "--", "s"),
    ("own cores, $N$=4000 (getrf_1d)", ("1d-own-4000",), ":", "^"),
]
def ecdf(v):
    v = np.sort(np.asarray(v, float)); return v, np.arange(1, len(v) + 1) / len(v)

fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw=dict(width_ratios=[1.35, 1]))
handles = []
for lab, cfgs, ls, mk in CFG:
    v = [int(r["late_ns"]) / 1e3 for r in rows if r["cfg"] in cfgs and r["build"] == "master"]
    x, y = ecdf(v)
    a.step(x, y, where="post", color=C_MASTER, ls=ls, lw=1.2)
    handles.append(plt.Line2D([], [], color="0.2", ls=ls, lw=1.2, marker=mk, mfc="white", ms=3.5,
                              label=f"{lab}, {len(v)} panels"))
    a.plot(np.median(v), 0.5, mk, color=C_MASTER, ms=3.5, mfc="white")
a.set_xscale("symlog", linthresh=1.0, linscale=0.5)
a.axvspan(0, 2e5, color=C_MASTER, alpha=0.08, lw=0)
a.axvline(0, color="0.3", lw=0.6)
a.set_xlim(-400, 2e5)
a.set_xticks([-100, -10, -1, 0, 1, 10, 100, 1e3, 1e4, 1e5],
             ["$-10^2$", "$-10$", "$-1$", "0", "1", "10", "$10^2$", "$10^3$", "$10^4$", "$10^5$"])
a.set_xlabel("last helper write $-$ thread 0 return (µs, symlog)")
a.set_ylabel("fraction of panels (ECDF)")
a.text(12, 0.6, "race window:\nhelper still writes\nafter the panel\nis released", fontsize=6.5, color=C_MASTER, ha="center", va="center")
a.text(-32, 0.12, "done\nbefore\nrelease", fontsize=6.3, color="0.35", ha="center", va="center")
a.set_title("master 93f94d24", fontsize=7.5, color=C_MASTER)

share, med = {}, {}
for lab, cfgs, ls, mk in CFG:
    v = [int(r["wait0_ns"]) / 1e3 for r in rows if r["cfg"] in cfgs and r["build"] == "fix"]
    p = sum(int(r["panel_ns"]) for r in rows if r["cfg"] in cfgs and r["build"] == "fix")
    x, y = ecdf(v)
    b.step(x, y, where="post", color=C_FIX, ls=ls, lw=1.2)
    med[cfgs[0]] = np.median(v); share[cfgs[0]] = 100 * sum(v) * 1e3 / p
    b.plot(med[cfgs[0]], 0.5, mk, color=C_FIX, ms=3.5, mfc="white")
b.text(2.6, 0.62, f"own cores: median {med['1d-own-378']:.1f} \u00b5s ($N$=378),\n"
                  f"{med['1d-own-4000']:.1f} \u00b5s ($N$=4000); {share['1d-own-378']:.2f}% and\n"
                  f"{share['1d-own-4000']:.2f}% of panel time", fontsize=6.3, color=C_FIX, ha="left", va="center")
b.text(700, 0.86, f"1 core: median {med['1d-one-378'] / 1e3:.1f} ms,\n{share['1d-one-378']:.1f}% of panel time",
       fontsize=6.3, color=C_FIX, ha="right", va="center")
b.set_xscale("log")
b.set_xlim(0.2, 1e4)
b.set_xlabel("thread 0 wait in the closing barrier (µs, log)")
b.set_title("fix f409652f", fontsize=7.5, color=C_FIX)
ft.panel_labels([a, b], style="ieee", x=-0.14, y=1.03)
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=6.5, handlelength=2.6)
fig.tight_layout(w_pad=1.5)
ft.save(fig, str(out / "fig_trace"))
print("wrote", out / "fig_trace.pdf")
