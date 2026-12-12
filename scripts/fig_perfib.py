"""guyot, 2 processes (one per socket, 32 cores each): GFlop/s and peak RSS per rank, master vs PR,
traffic through the InfiniBand HCA (top) and shared-memory control (bottom)."""
import csv, sys, statistics as st, numpy as np
from collections import defaultdict
from common import *
src = sys.argv[1] if len(sys.argv) > 1 else "../multinode/resultsib.csv"
rows = [r for r in csv.DictReader(open(src)) if r["ok"] == "1" and r["gflops"]]
D = defaultdict(list)
for r in rows: D[(r["net"], r["kernel"], r["uplo"], r["build"])].append(r)
kern = ["dsyrk", "zherk", "dsyr2k", "zher2k", "dsymm", "zhemm"]
cases = [(k, u) for k in kern for u in "LU"]
fig, axes = plt.subplots(2, 2, figsize=(10, 5.4), sharex=True)
x = np.arange(len(cases)); w = 0.38
titles = {"ib": "2 processes, traffic through the InfiniBand HCA (UCX rc_mlx5, loopback)",
          "shm": "control: same 2 processes, shared memory (ob1/sm)"}
for row, net in enumerate(["ib", "shm"]):
    for col, (field, scale, ylab) in enumerate([("gflops", 1, "GFlop/s"), ("maxrss_max_kb", 1/1024/1024, "Peak RSS per rank (GB)")]):
        ax = axes[row, col]
        med = {}
        for i, b in enumerate(["base", "pr"]):
            vals = [[float(r[field]) * scale for r in D[(net, k, u, b)]] for k, u in cases]
            med[b] = [st.median(v) for v in vals]
            err = [[m - min(v) for m, v in zip(med[b], vals)], [max(v) - m for m, v in zip(med[b], vals)]]
            ax.bar(x + (i - 0.5) * w, med[b], w, yerr=err if field == "gflops" else None,
                   color=BASE if b == "base" else PR, label="master" if b == "base" else "this PR",
                   error_kw=dict(lw=0.6, capsize=1.5, ecolor="0.25"))
        for xi, (bm, pm) in enumerate(zip(med["base"], med["pr"])):
            ratio = pm / bm
            top = max(bm, pm) * (1.07 if field == "gflops" else 1.03)
            lab = f"{ratio:.2f}×" if field == "gflops" else f"−{(1-ratio)*100:.0f}%"
            ax.text(xi, top, lab, ha="center", va="bottom", fontsize=7.5, color=PR if field == "gflops" else "0.25")
        ax.set_ylabel(ylab)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        if col == 0: ax.set_title(titles[net], loc="left")
        ax.grid(axis="x", visible=False)
for ax in axes[-1]:
    ax.set_xticks(x, [u for k, u in cases])
    for j, k in enumerate(kern):
        ax.text(2 * j + 0.5, -0.16, NAMES[k], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9)
for ax in axes.flat:
    for j in range(1, len(kern)): ax.axvline(2 * j - 0.5, color="0.9", lw=0.6, zorder=0)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.96))
save(fig, "fig_perfib")
