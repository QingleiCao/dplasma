"""Trace statistics for the guyot InfiniBand runs: one row per (run, kernel, build)."""
import os, sys, pandas as pd
from trace_stats import stats
runs = ["r1/", "r2/", "r3/"]; kern = sys.argv[2:] or ["dsyrk", "dsyr2k", "dsymm"]
rows = []
for r in runs:
    for k in kern:
        for b in ["base", "pr"]:
            s = stats(f"{r}{k}-{b}"); s.update(kernel=k, build=b, run=r); rows.append(s)
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
print(df.drop(columns=["tag"]).to_string(float_format=lambda v: f"{v:.3f}"))
print(df.groupby(["kernel", "build"])[["span_s", "span_min", "work_s", "util", "gemm_ms", "nrcv", "rcv_gb", "rcv_lat_ms", "inflight_mb"]].median().to_string(float_format=lambda v: f"{v:.3f}"))
