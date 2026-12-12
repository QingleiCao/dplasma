import pandas as pd, numpy as np, os
STATS = os.environ.get("STATS", "trace_stats.csv"); CORES = int(os.environ.get("CORES", 36))
STEM = os.environ.get("STEM", "fig_breakdown"); XMAX = float(os.environ.get("XMAX", 400))
from common import *
df = pd.read_csv(STATS)
m = df.groupby(["kernel", "build"])[["span_s", "work_s", "rcv_lat_ms", "inflight_mb"]].median()
kern = ["dsyrk", "dsyr2k", "dsymm"]
fig, axes = plt.subplots(1, 3, figsize=(10, 2.5), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
ax = axes[0]; y = []; lab = []
for i, k in enumerate(kern):
    for j, (b, name) in enumerate([("base", "master"), ("pr", "this PR")]):
        r = m.loc[(k, b)]; pos = i * 2.6 + j
        tot = CORES * r.span_s; work = r.work_s
        ax.barh(pos, work, color=BASE if b == "base" else PR, height=0.8)
        ax.barh(pos, tot - work, left=work, color="white", edgecolor=BASE if b == "base" else PR, hatch="////", lw=0.6, height=0.8)
        ax.text(tot + XMAX * 0.0075, pos, f"{r.span_s:.1f} s, {100*work/tot:.0f}% busy", va="center", fontsize=8)
        y.append(pos); lab.append(f"{NAMES[k]} {name}")
ax.set_yticks(y, lab); ax.invert_yaxis(); ax.set_xlim(0, XMAX); ax.grid(axis="y", visible=False)
ax.set_xlabel(f"core-seconds ({CORES} cores × makespan)")
ax.set_title("(a) task execution (solid) vs idle (hatched)", loc="left")
for ax, col, ttl, xl, log in [(axes[1], "rcv_lat_ms", "(b) median transfer time", "ms (log)", True),
                              (axes[2], "inflight_mb", "(c) peak incoming in flight", "MB per rank (log)", True)]:
    x = np.arange(len(kern)); w = 0.38
    for j, (b, name) in enumerate([("base", "master"), ("pr", "this PR")]):
        v = [m.loc[(k, b)][col] for k in kern]
        ax.bar(x + (j - 0.5) * w, v, w, color=BASE if b == "base" else PR, label=name)
        for xi, vi in zip(x, v): ax.text(xi + (j - 0.5) * w, vi * 1.15, f"{vi:.0f}" if vi >= 10 else f"{vi:.1f}", ha="center", fontsize=7.5)
    ax.set_yscale("log"); ax.set_xticks(x, [NAMES[k] for k in kern]); ax.set_title(ttl, loc="left"); ax.set_ylabel(xl)
    ax.set_ylim(0.5, ax.get_ylim()[1] * 12); ax.grid(axis="x", visible=False)
axes[2].legend(loc="upper center", ncol=2)
fig.tight_layout(); save(fig, STEM)
