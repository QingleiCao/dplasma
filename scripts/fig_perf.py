import csv, statistics as st, numpy as np
from collections import defaultdict
from common import *
rows = [r for r in csv.DictReader(open("../results.csv")) if r["ok"] == "1"]
D = defaultdict(list)
for r in rows: D[(int(r["nproc"]), r["kernel"], r["uplo"], r["build"])].append(r)
kern = ["dsyrk", "zherk", "dsyr2k", "zher2k", "dsymm", "zhemm"]
cases = [(k, u) for k in kern for u in "LU"]
fig, axes = plt.subplots(3, 2, figsize=(10, 7.6), sharex=True)
x = np.arange(len(cases)); w = 0.38
for row, np_ in enumerate([1, 4, 8]):
    for col, (field, scale, ylab) in enumerate([("gflops", 1, "GFlop/s"), ("maxrss_max_kb", 1/1024/1024, "Peak RSS per rank (GB)")]):
        ax = axes[row, col]
        for i, b in enumerate(["base", "pr"]):
            vals = [[float(r[field]) * scale for r in D[(np_, k, u, b)]] for k, u in cases]
            med = [st.median(v) for v in vals]
            err = [[m - min(v) for m, v in zip(med, vals)], [max(v) - m for m, v in zip(med, vals)]]
            ax.bar(x + (i - 0.5) * w, med, w, yerr=err if field == "gflops" else None,
                   color=BASE if b == "base" else PR, label="master" if b == "base" else "this PR",
                   error_kw=dict(lw=0.6, capsize=1.5, ecolor="0.25"))
            if b == "pr": prmed = med
            else: bmed = med
        for xi, (bm, pm) in enumerate(zip(bmed, prmed)):
            ratio = pm / bm
            txt = f"{ratio:.2f}×"
            if np_ > 1:
                top = max(bm, pm) * (1.07 if field == "gflops" else 1.03)
                lab = txt if field == "gflops" else f"−{(1-ratio)*100:.0f}%"
                ax.text(xi, top, lab, ha="center", va="bottom", fontsize=7.5, color=PR if field == "gflops" else "0.25")
        ax.set_ylabel(ylab)
        ax.set_ylim(0, ax.get_ylim()[1] * (1.22 if np_ > 1 else 1.08))
        ax.set_title(f"{np_} process{'es' if np_ > 1 else ''}" + ("" if np_ == 1 else f" ({'2×2' if np_ == 4 else '2×4'} grid, {36//np_} cores each)") + (", 36 threads" if np_ == 1 else ""), loc="left")
        ax.grid(axis="x", visible=False)
for ax in axes[-1]:
    ax.set_xticks(x, [u for k, u in cases])
    for j, k in enumerate(kern):
        ax.text(2 * j + 0.5, -0.16, NAMES[k], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9)
for ax in axes.flat:
    for j in range(1, len(kern)): ax.axvline(2 * j - 0.5, color="0.9", lw=0.6, zorder=0)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.97))
save(fig, "fig_perf")
