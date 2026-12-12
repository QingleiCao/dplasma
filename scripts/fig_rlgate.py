"""Rank-local gate prototype (experiment only, not part of the PR) against the PR, both at window 2.
(a) GFlop/s of the prototype divided by the PR's in the same repetition (paired); one dot per repetition,
    bar = median. 1x2: guyot, 2 ranks over the HCA. 2x2, 1x4, 4x1: methane, 4 ranks, shared memory.
(b) Activation messages (data + control, all ranks) per SYRK L trace, median of 3; label = threads busy.
Usage: fig_rlgate.py resultsrl.csv resultsrl4.csv trace_stats_rl.csv trace_stats_rl4.csv [stem]"""
import csv, sys, statistics as st
from collections import defaultdict
from common import *
f_ib, f_4, t_ib, t_4 = sys.argv[1:5]
stem = sys.argv[5] if len(sys.argv) > 5 else "fig_rlgate"
G = defaultdict(dict)  # (grid, uplo, rep) -> case -> gflops
for f, grid in [(f_ib, "1x2"), (f_4, None)]:
    for r in csv.DictReader(open(f)):
        if r["ok"] != "1" or not r["gflops"] or r["build"] == "base": continue
        G[(grid or r["grid"], r["uplo"], r["rep"])][r["build"] + r["lookx"]] = float(r["gflops"])
grids = ["1x2", "2x2", "1x4", "4x1"]
lab = {"1x2": "1×2\nguyot, IB", "2x2": "2×2\nmethane", "1x4": "1×4\nmethane", "4x1": "4×1\nmethane"}
sty = {"L": dict(color=PR, marker="o"), "U": dict(color=ACCENT, marker="s")}
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
for i, g in enumerate(grids):
    for u, dx in [("L", -0.14), ("U", 0.14)]:
        v = [x["rl2"] / x["lk2"] for (gg, uu, _), x in G.items() if gg == g and uu == u and "rl2" in x and "lk2" in x]
        a.scatter([i + dx] * len(v), v, s=12, alpha=0.6, lw=0, zorder=3, **sty[u])
        m = st.median(v)
        a.plot([i + dx - 0.1, i + dx + 0.1], [m, m], color=sty[u]["color"], lw=2, zorder=4,
               label=f"uplo={u}" if i == 0 else None)
        a.annotate(f"{m:.2f}", (i + dx, max(v)), textcoords="offset points", xytext=(0, 4),
                   ha="center", fontsize=7, color=sty[u]["color"])
a.axhline(1, color="0.4", lw=0.7)
a.axvline(0.5, color="0.8", lw=0.7, ls=":")
a.set_xticks(range(len(grids)), [lab[g] for g in grids])
a.set_xlim(-0.6, len(grids) - 0.4)
a.set_ylabel("GFlop/s, rank-local gate ÷ this PR\n(window 2, same repetition)")
a.set_title("(a) SYRK, paired speed, 7 repetitions per grid", loc="left")
a.legend(frameon=False, loc="lower left", title="bar = median", title_fontsize=7)
T = defaultdict(list)
for f, grid in [(t_ib, "1x2"), (t_4, None)]:
    for r in csv.DictReader(open(f)):
        case = r["case"].rstrip("0123456789")
        if r["case"] not in ("lk2", "rl2", "lk", "rl"): continue
        T[(grid or r["grid"], case)].append((int(r["nact"]), float(r["util"])))
tg = [g for g in grids if (g, "lk") in T]
w = 0.38
for j, (c, col, name) in enumerate([("lk", BASE, "this PR"), ("rl", PR, "rank-local gate")]):
    for i, g in enumerate(tg):
        nact = st.median(x[0] for x in T[(g, c)]) / 1e3
        util = st.median(x[1] for x in T[(g, c)])
        b.bar(i + (j - 0.5) * w, nact, w, color=col, label=name if i == 0 else None)
        b.annotate(f"{util:.0%}", (i + (j - 0.5) * w, nact), textcoords="offset points", xytext=(0, 2),
                   ha="center", fontsize=7)
b.set_xticks(range(len(tg)), [lab[g] for g in tg])
b.set_ylabel("Activation messages (thousands)")
b.set_title("(b) SYRK L traces, median of 3; label = threads busy", loc="left")
b.legend(frameon=False, loc="upper left")
b.set_ylim(0, 160)
fig.tight_layout()
save(fig, stem)
