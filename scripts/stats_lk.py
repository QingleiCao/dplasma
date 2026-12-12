"""Trace statistics for SYRK L on guyot (2 ranks over the HCA) at look-ahead windows 2 and 3."""
import sys, pandas as pd
from trace_stats import stats
rows = []
for r in ["r1/", "r2/", "r3/"]:
    for w in ["w2", "w3"]:
        s = stats(f"{r}dsyrk-{w}"); s.update(kernel="dsyrk", window=w, run=r); rows.append(s)
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
print(df.drop(columns=["tag"]).to_string(float_format=lambda v: f"{v:.3f}"))
print(df.groupby(["window"])[["span_s", "span_min", "work_s", "util", "busy", "gemm_ms", "nrcv", "rcv_gb", "rcv_lat_ms", "inflight_mb"]].median().to_string(float_format=lambda v: f"{v:.3f}"))
