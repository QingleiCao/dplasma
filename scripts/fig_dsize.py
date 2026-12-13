#!/usr/bin/env python3
"""Figure 2 of the #177 report: what commit 2 (c_per_gpu >= 1) changes on two GPUs per process.
(a) d chosen by the wrapper (gdb); (b) tiles copied into GPU memory, host-to-device and device-to-device,
summed over GPUs and ranks (PaRSEC device statistics, median over the statistics runs);
(c) every timed GEMM divided by the median of the GEMMs before the change, per CPU layout and configuration,
    grouped by launch (runs above 1.6 drawn on the edge). From nruns.csv (job-177c.sh, --nruns 11, run 1
    dropped) when a data dir has one, else from timing.csv (one GEMM per launch).
Before = 9debf96a merged into master (177prevmerge), after = the PR head merged into master (177merge).

usage: fig_dsize.py <figures dir> <data dir> [<data dir> ...]
bcd.csv and stats.csv rows are read from every data dir; nruns.csv (or timing.csv) from the last dir that has one.
"""
import csv, os, sys, statistics
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import figtools as ft

F, DIRS = sys.argv[1], sys.argv[2:]
plt.style.use(os.path.join(os.path.dirname(__file__), "paper.mplstyle"))

def rd(name, last_only=False):
    rows, dirs = [], [d for d in DIRS if os.path.exists(os.path.join(d, name))]
    for d in (dirs[-1:] if last_only else dirs):
        rows += list(csv.DictReader(open(os.path.join(d, name))))
    return rows

bcd, stats = rd("bcd.csv"), rd("stats.csv")
nruns = [r for r in rd("nruns.csv", last_only=True) if r["rc"] == "0" and int(r["run"]) > 1]
timing = rd("timing.csv", last_only=True)
TILE = 320 * 320 * 8                      # bytes of one double tile
NEEDED_A = 20 * 40 + 2 * 40 + 20          # config A: every tile of A once, B once per GPU, C once
CFG = ["A", "B"]
XL = {"A": "A\n($1{\\times}1$)", "B": "B\n($2{\\times}2$)"}
VAR = [("177prevmerge", "before (9debf96a)", ft.GRAY), ("177merge", "after (this PR)", ft.PALETTE[0])]
W = 0.34

def sel(rows, v, c):
    return [r for r in rows if r["variant"] == v and r["cfg"] == c]

fig, axes = plt.subplots(1, 3, figsize=ft.figsize("nsf", 1, aspect=0.36),
                         gridspec_kw=dict(width_ratios=[0.7, 1.0, 1.75]))

# (a) d
ax = axes[0]
for vi, (v, lab, col) in enumerate(VAR):
    for ci, c in enumerate(CFG):
        r = sel(bcd, v, c)
        if not r: continue
        y = float(r[0]["d"]); x = ci + (vi - 0.5) * W
        ax.bar(x, y, W, color=col, edgecolor="0.2", linewidth=0.5, label=lab if ci == 0 else None, zorder=2)
        ax.text(x, y + 0.06, f"{y:.0f}", ha="center", va="bottom", fontsize=6.5)
ax.set_ylabel("$d$ (tiles of $K$ per block)")
ax.set_ylim(0, 6)
ax.legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=1.0)

# (b) tiles copied into GPU memory, H2D (solid) + D2D (hatched)
ax = axes[1]
for vi, (v, lab, col) in enumerate(VAR):
    for ci, c in enumerate(CFG):
        rs = sel(stats, v, c)
        if not rs: continue
        h = statistics.median(float(r["h2d_bytes"]) / TILE for r in rs)
        d = statistics.median(float(r["d2d_bytes"]) / TILE for r in rs)
        tot = [(float(r["h2d_bytes"]) + float(r["d2d_bytes"])) / TILE for r in rs]
        x = ci + (vi - 0.5) * W
        ax.bar(x, h, W, color=col, edgecolor="0.2", linewidth=0.5, zorder=2)
        ax.bar(x, d, W, bottom=h, color="white", edgecolor=col if vi else "0.35", hatch="////", linewidth=0.5, zorder=2)
        if len(tot) > 1:
            m = statistics.median(tot)
            ax.errorbar(x, m, yerr=[[m - min(tot)], [max(tot) - m]], fmt="none", ecolor="0.15", elinewidth=0.6, capsize=1.5, zorder=3)
        ax.text(x, max(tot) + 15, f"{statistics.median(tot):.0f}", ha="center", va="bottom", fontsize=6.5)
ax.hlines(NEEDED_A, -W - 0.06, W + 0.06, colors="0.1", linestyles=":", linewidth=0.9, zorder=4,
          label="tiles A needs, each once")
ax.bar(0, 0, 0, color="0.85", edgecolor="0.2", linewidth=0.5, label="host to device")
ax.bar(0, 0, 0, color="white", edgecolor="0.35", hatch="////", linewidth=0.5, label="device to device")
ax.legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=1.4, bbox_to_anchor=(0.0, 1.04))
ax.set_ylabel("Tiles copied into GPU memory")
ax.set_ylim(0, 1550)

# (c) time relative to the median before the change, same layout and configuration; each launch's GEMMs
# share one x position, so a launch that runs slow throughout shows as one raised column.
# Runs above YMAX are drawn as triangles on the edge.
YMAX = 1.6
ax = axes[2]
if nruns:
    GRP = [(c, lay) for c in CFG for lay in ("orig", "bound")]
    GL = {"orig": "taskset", "bound": "bound"}
    src, n = "nruns.csv", None
else:
    GRP = [(c, None) for c in CFG]
    src = "timing.csv"
def cell(v, c, lay):
    if lay is None:
        return {1: [float(r["time_s"]) for r in sel(timing, v, c) if r["time_s"]]}
    d = {}
    for r in sel(nruns, v, c):
        if r["layout"] == lay:
            d.setdefault(int(r["launch"]), []).append(float(r["time_s"]))
    return d
WC = 0.40
for gi, (c, lay) in enumerate(GRP):
    ref = statistics.median([t for ts in cell("177prevmerge", c, lay).values() for t in ts])
    for vi, (v, lab, col) in enumerate(VAR):
        d = cell(v, c, lay); x0 = gi + (vi - 0.5) * WC; L = sorted(d)
        allt = []
        for li, k in enumerate(L):
            t = [y / ref for y in d[k]]; allt += t
            xs = x0 + (li - (len(L) - 1) / 2) * (0.30 * WC / max(len(L) - 1, 1)) if len(L) > 1 else None
            jit = [(xs if xs is not None else x0) + (j - (len(t) - 1) / 2) * (0.004 if xs is not None else min(0.018, 0.26 / max(len(t), 1)))
                   for j in range(len(t))]
            inn = [(j, y) for j, y in zip(jit, t) if y <= YMAX]; out = [j for j, y in zip(jit, t) if y > YMAX]
            ax.scatter([j for j, _ in inn], [y for _, y in inn], s=3.5, color=col, edgecolor="0.25", linewidth=0.2,
                       zorder=3, marker="o" if vi else "s")
            if out:
                ax.scatter(out, [YMAX - 0.015] * len(out), s=7, color=col, edgecolor="0.2", linewidth=0.3,
                           zorder=3, marker="^", clip_on=False)
        nout = sum(y > YMAX for y in allt)
        if nout:
            ax.text(x0, YMAX + 0.02, f"{nout}", ha="center", va="bottom", fontsize=6)
        m = statistics.median(allt)
        ax.hlines(m, x0 - WC / 2 + 0.02, x0 + WC / 2 - 0.02, colors="0.1", linewidth=1.0, zorder=4)
ax.axhline(1.0, color="0.5", linestyle=":", linewidth=0.7, zorder=1)
ax.set_ylim(0.7, YMAX)
ax.set_ylabel("Time / median before")
job = os.path.basename(os.path.normpath([d for d in DIRS if os.path.exists(os.path.join(d, src))][-1]))
if nruns:
    nl = len({r["launch"] for r in nruns}); nr = len(nruns) // (len(GRP) * 2 * nl)
    note = f"{nl} launches $\\times$ {nr} GEMMs each, job {job}"
else:
    note = f"{len(sel(timing, '177prevmerge', 'A'))} runs each, job {job}"
ax.text(0.98, 0.02, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
ax.set_xticks(range(len(GRP)))
ax.set_xticklabels([XL[c] if lay is None else f"{c}, {GL[lay]}" for c, lay in GRP], fontsize=7)
ax.set_xlim(-0.6, len(GRP) - 0.4)

for ax in axes[:2]:
    ax.set_xticks(range(len(CFG))); ax.set_xticklabels([XL[c] for c in CFG], fontsize=7)
    ax.set_xlim(-0.6, len(CFG) - 0.4)
ft.panel_labels(axes, style="ieee", x=-0.30, y=1.0)
fig.tight_layout(w_pad=1.0)
ft.save(fig, os.path.join(F, "fig_dsize"))
