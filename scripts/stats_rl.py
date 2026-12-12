"""Trace statistics for SYRK L on guyot (2 ranks over the HCA): PR (lk2) vs rank-local gate prototype (rl2, rl3).
nact = activation messages (data + control); nrcv = data payloads."""
import sys, pandas as pd
from trace_stats import stats
rows = []
for r in ["r1/", "r2/", "r3/"]:
    for b in ["lk2", "rl2", "rl3"]:
        s = stats(f"{r}dsyrk-{b}"); s.update(kernel="dsyrk", case=b, run=r); rows.append(s)
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
print(df.drop(columns=["tag"]).to_string(float_format=lambda v: f"{v:.3f}"))
print(df.groupby(["case"])[["span_s", "span_min", "work_s", "util", "busy", "gemm_ms", "nact", "nrcv", "rcv_gb", "rcv_lat_ms", "inflight_mb"]].median().to_string(float_format=lambda v: f"{v:.3f}"))
