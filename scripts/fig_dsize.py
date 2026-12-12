#!/usr/bin/env python3
"""Figure 2 of the #177 report: what commit 2 (c_per_gpu >= 1) changes, measured on two GPUs per process.
(a) d chosen by the wrapper (gdb), (b) host-to-device traffic (PaRSEC device statistics),
(c) time of the GEMM (median of the timed runs, bars = min..max). Before = 9debf96a, after = the PR head.

usage: fig_dsize.py <data dir> <figures dir>
"""
import csv, os, sys, statistics
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import figtools as ft

D, F = sys.argv[1], sys.argv[2]
plt.style.use(os.path.join(os.path.dirname(__file__), "paper.mplstyle"))
rd = lambda n: list(csv.DictReader(open(os.path.join(D, n))))
bcd, stats, timing = rd("bcd.csv"), rd("stats.csv"), rd("timing.csv")
CFG = {"A": "A: 1 process\n$6400\\times320\\times12800$", "B": "B: 4 processes, $2\\times2$\n$3200\\times960\\times12800$"}
VAR = [("177prevmerge", "before (9debf96a)", ft.GRAY, "//"), ("177merge", "after (this PR)", ft.PALETTE[0], "")]

def get(rows, v, c, key):
    return [float(r[key]) for r in rows if r["variant"] == v and r["cfg"] == c and r[key] not in ("", None)]

fig, axes = plt.subplots(1, 3, figsize=ft.figsize("nsf", 1, aspect=0.36))
w = 0.36
for ai, (ax, key, ylabel) in enumerate(zip(axes, ["d", "h2d", "time"],
                                       ["$d$ (tiles along $K$)", "Host-to-device traffic (GB)", "GEMM time (s)"])):
    for vi, (v, lab, col, hatch) in enumerate(VAR):
        xs, ys, lo, hi = [], [], [], []
        for ci, c in enumerate("AB"):
            if key == "d":
                vals = get(bcd, v, c, "d")
            elif key == "h2d":
                vals = [x / 1e9 for x in get(stats, v, c, "h2d_bytes")]
            else:
                vals = get(timing, v, c, "time_s")
            if not vals:
                continue
            m = statistics.median(vals)
            xs.append(ci + (vi - 0.5) * w); ys.append(m); lo.append(m - min(vals)); hi.append(max(vals) - m)
        bars = ax.bar(xs, ys, w, color=col if not hatch else "white", edgecolor=col if not hatch else "0.35",
                      hatch=hatch, linewidth=0.6, label=lab, zorder=2)
        if key == "time":
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="0.15", elinewidth=0.6, capsize=1.5, zorder=3)
        if key == "d":
            for x, y in zip(xs, ys):
                ax.text(x, y + 0.08, f"{y:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels([CFG["A"], CFG["B"]], fontsize=6.5)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
axes[0].legend(loc="upper right", frameon=False, fontsize=6.5)
ft.panel_labels(axes, style="ieee", x=-0.28, y=1.0)
fig.tight_layout(w_pad=1.2)
ft.save(fig, os.path.join(F, "fig_dsize"))
