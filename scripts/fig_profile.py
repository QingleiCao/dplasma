import sys, os, numpy as np, pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib import cm, colors
from common import *
from trace_stats import load
kern = sys.argv[1]; title = {"dsyrk": "SYRK", "dsyr2k": "SYR2K", "dsymm": "SYMM"}[kern]
builds = [tuple(x.split(":")) for x in os.environ["BUILDS"].split(",")] if "BUILDS" in os.environ else [("base", "master"), ("pr", "this PR")]
RUN = os.environ.get("RUN", ""); E = {b: load(f"{RUN}{kern}-{b}") for b, _ in builds}
def prep(e):
    task = e[e.name.str.contains("::") & ~e.name.str.startswith("PARSEC RUNTIME")].copy()
    t0 = task.begin.min()
    for c in ("begin", "end"): e[c + "_s"] = (e[c] - t0) / 1e9; task[c + "_s"] = (task[c] - t0) / 1e9
    return task
T = {b: prep(E[b]) for b, _ in builds}
xmax = max(T[b].end_s.max() for b in T) * 1.01
kmax = max(T[b].k.max() for b in T)
norm = colors.Normalize(0, kmax); cmap = plt.get_cmap("viridis")
fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1]))
for col, (b, lab) in enumerate(builds):
    e = E[b]; task = T[b]
    ax = axes[0, col]
    r0 = task[task.node_id == 0]
    streams = sorted(r0.stream_id.unique())
    for i, s in enumerate(streams):
        g = r0[r0.stream_id == s]
        verts = [[(x0, i - 0.4), (x0, i + 0.4), (x1, i + 0.4), (x1, i - 0.4)] for x0, x1 in zip(g.begin_s, g.end_s)]
        pc = PolyCollection(verts, facecolors=cmap(norm(g.k.fillna(0).values)), edgecolors="none", rasterized=True)
        ax.add_collection(pc)
    ax.set_ylim(-0.6, len(streams) - 0.4); st = max(1, len(streams) // 8); ax.set_yticks(range(0, len(streams), st), [str(i) for i in range(0, len(streams), st)])
    ax.set_title(f"({'ab'[col]}) {lab}: {title}, rank 0 compute threads", loc="left")
    ax.grid(False)
    if col == 0: ax.set_ylabel("thread")
    # in-flight incoming payload per rank
    ax = axes[1, col]
    rcv = e[e.name == "RDEP_DATA_PLD_RCV"]
    peak = 0
    for r, rr in rcv.groupby("node_id"):
        ev = pd.concat([pd.DataFrame({"t": rr.begin_s, "d": rr.msg_size}), pd.DataFrame({"t": rr.end_s, "d": -rr.msg_size})]).sort_values("t")
        y = ev.d.cumsum() / 2**30; peak = max(peak, y.max())
        ax.step(ev.t, y, where="post", lw=1.1 if r == 0 else 0.8, color=(BASE if b == builds[0][0] else PR) if r == 0 else ("0.82" if b == builds[0][0] else "#9cc9e6"),
                label="rank 0" if r == 0 else ("other ranks" if r == 1 else None), zorder=3 if r == 0 else 2)
    ax.set_title(f"({'cd'[col]}) {lab}: incoming transfers in flight, peak {peak*1024:.0f} MB", loc="left")
    ax.legend(loc="upper right")
    ax.set_xlabel("time since first task (s)")
    if col == 0: ax.set_ylabel("posted, not yet completed\nreceives per rank (GB)")
ymax = max(a.get_ylim()[1] for a in axes[1]); [a.set_ylim(0, ymax) for a in axes[1]]
axes[0, 0].set_xlim(0, xmax)
fig.tight_layout(rect=(0, 0, 0.93, 1))
cax = fig.add_axes([0.94, 0.47, 0.012, 0.45])
fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, label="k step")
save(fig, os.environ.get("STEM", "fig_profile") + f"_{kern}")
