"""Look-ahead window sweep (guyot, 2 ranks over the HCA).
Top row: GFlop/s relative to window 2 in the same repetition (paired, so slow drifts of the shared
node cancel); one dot per repetition, line through the medians; master plotted at its own x position.
Bottom row: peak RSS per rank (median), master as a horizontal reference.
lookX >= mt disables the gating (behaves like master).
Usage: fig_lookx.py results.csv [output_stem]"""
import csv, sys, statistics as st, numpy as np
from collections import defaultdict
from common import *
src = sys.argv[1] if len(sys.argv) > 1 else "../multinode/resultslk2.csv"
rows = [r for r in csv.DictReader(open(src)) if r["ok"] == "1" and r["gflops"]]
D = defaultdict(list); G = defaultdict(dict)
for r in rows:
    D[(r["kernel"], r["uplo"], r["build"], int(r["lookx"]))].append(r)
    G[(r["kernel"], r["uplo"], r["rep"])][int(r["lookx"])] = float(r["gflops"])
W = sorted({int(r["lookx"]) for r in rows if r["build"] == "lk"})
nrep = len({r["rep"] for r in rows})
sty = {"L": dict(color=PR, marker="o", ls="-"), "U": dict(color=ACCENT, marker="s", ls="--")}
off = {"L": -0.035, "U": 0.035}  # small horizontal offset (in log2 units) so L and U dots do not overlap
xm = W[0] / 1.5                   # x position of master in the ratio panels
fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True)
for col, k in enumerate(["dsyrk", "zherk"]):
    ax = axes[0, col]
    for u in "LU":
        reps = [g for (kk, uu, _), g in G.items() if kk == k and uu == u and 2 in g]
        med = []
        for w in [0] + W:
            v = [g[w] / g[2] for g in reps if w in g]
            x = (xm if w == 0 else w) * 2 ** off[u]
            ax.scatter([x] * len(v), v, s=9, color=BASE if w == 0 else sty[u]["color"], marker=sty[u]["marker"],
                       alpha=0.55, lw=0, zorder=3)
            if w == 0:
                ax.scatter([x], [st.median(v)], s=40, color=BASE, marker="_", lw=1.6, zorder=4)
            else:
                med.append(st.median(v))
        ax.plot([w * 2 ** off[u] for w in W], med, label=f"this PR, uplo={u} (median)", ms=4, lw=1.2, **sty[u])
    ax.axhline(1, color="0.4", lw=0.7)
    ax.set_ylabel("GFlop/s relative to\nwindow 2, same repetition")
    ax.set_title(f"({'ab'[col]}) {NAMES[k]}: paired speed, {nrep} repetitions", loc="left")
    ax = axes[1, col]
    for u in "LU":
        med = [st.median([float(r["maxrss_max_kb"]) / 2**20 for r in D[(k, u, "lk", w)]]) for w in W]
        ax.plot(W, med, ms=4, lw=1.2, **sty[u])
        b = st.median([float(r["maxrss_max_kb"]) / 2**20 for r in D[(k, u, "base", 0)]])
        ax.axhline(b, color=BASE, ls=sty[u]["ls"], lw=1.0)
    ax.text(W[-1], b, "master ", ha="right", va="bottom", fontsize=7.5, color="0.35")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.set_ylabel("Peak RSS per rank (GB)")
    ax.set_title(f"({'cd'[col]}) {NAMES[k]}: memory", loc="left")
    ax.set_xlabel("look-ahead window lookX (k steps)")
for ax in axes.flat:
    ax.set_xscale("log", base=2); ax.minorticks_off()
    ax.axvline(2, color="0.4", ls=":", lw=0.8)
    ax.set_xticks([xm] + W, ["master"] + [str(w) for w in W])
    ax.set_xlim(xm / 1.25, W[-1] * 1.2)
h, l = axes[0, 0].get_legend_handles_labels()
h.append(plt.Line2D([], [], color=BASE, marker="_", ls="", ms=8, mew=1.6)); l.append("master (median)")
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, sys.argv[2] if len(sys.argv) > 2 else "fig_lookx")
