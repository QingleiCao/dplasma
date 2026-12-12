"""Trace statistics for the 4-rank methane traces (SYRK L, window 2): PR (lk) vs rank-local gate (rl), grids 2x2 (g2) and 1x4 (g1).
Adds per-rank all-idle time: time between the rank's first and last task with no compute task running."""
import sys, numpy as np, pandas as pd
from trace_stats import stats, load
def idle(tag):
    e = load(tag); t = e[e.name.str.contains("::") & ~e.name.str.startswith("PARSEC RUNTIME")]
    out = []
    for rank, g in t.groupby("node_id"):
        ev = pd.concat([pd.DataFrame({"t": g.begin, "d": 1}), pd.DataFrame({"t": g.end, "d": -1})]).sort_values(["t", "d"])
        run = ev.d.cumsum().values[:-1]; dt = np.diff(ev.t.values)
        out.append(dict(rank=rank, span=(g.end.max() - g.begin.min()) / 1e9, all_idle_s=dt[run == 0].sum() / 1e9,
                        work_s=(g.end - g.begin).sum() / 1e9))
    return pd.DataFrame(out)
rows, per = [], []
for r in ["r1/", "r2/", "r3/"]:
    for g in ["g2", "g1"]:
        for b in ["lk", "rl"]:
            tag = f"{r}dsyrk-{g}-{b}"; s = stats(tag); d = idle(tag)
            s.update(grid={"g2": "2x2", "g1": "1x4"}[g], case=b, run=r, all_idle_sum_s=d.all_idle_s.sum(),
                     all_idle_max_s=d.all_idle_s.max(), work_imbalance=d.work_s.max() / d.work_s.mean())
            rows.append(s); d["tag"] = tag; per.append(d)
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
pd.concat(per).to_csv(sys.argv[1].replace(".csv", "_ranks.csv"), index=False)
print(df.drop(columns=["tag"]).to_string(float_format=lambda v: f"{v:.3f}"))
print(df.groupby(["grid", "case"])[["span_s", "span_min", "util", "nact", "nrcv", "rcv_lat_ms", "inflight_mb", "all_idle_sum_s", "work_imbalance"]].median().to_string(float_format=lambda v: f"{v:.3f}"))
