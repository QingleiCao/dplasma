"""Paired analysis of the 4-rank rank-local gate sweep (methane): median GFlop/s, peak RSS and ratios per grid."""
import csv, sys, statistics as st, collections
R = [r for r in csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "../multinode/resultsrl4.csv"))]
bad = [r for r in R if r["ok"] != "1" or not r["gflops"]]
print(f"{len(R)} runs, {len(bad)} bad")
R = [r for r in R if r["ok"] == "1" and r["gflops"]]
G = collections.defaultdict(dict); V = collections.defaultdict(list); M = collections.defaultdict(list)
for r in R:
    c = r["build"] + (r["lookx"] if r["build"] != "base" else "")
    G[(r["grid"], r["uplo"], r["rep"])][c] = float(r["gflops"])
    V[(r["grid"], r["uplo"], c)].append(float(r["gflops"])); M[(r["grid"], r["uplo"], c)].append(int(r["maxrss_max_kb"]) / 2**20)
for g in sorted({r["grid"] for r in R}, key=lambda x: ["2x2", "1x4", "4x1"].index(x)):
    for u in "LU":
        print(f"-- grid {g}, uplo {u}")
        for c in ["base", "lk2", "lk3", "rl2", "rl3"]:
            v = V[(g, u, c)]
            if v: print(f"   {c:5s} {st.median(v):6.0f} ({min(v):.0f}-{max(v):.0f})  rss {st.median(M[(g, u, c)]):.2f} GB  n={len(v)}")
        reps = [x for (gg, uu, _), x in G.items() if gg == g and uu == u]
        for a, b in [("rl2", "lk2"), ("rl2", "lk3"), ("lk3", "lk2"), ("rl3", "rl2"), ("lk2", "base"), ("rl2", "base")]:
            v = [x[a] / x[b] for x in reps if a in x and b in x]
            if v: print(f"   {a}/{b}: med {st.median(v):.3f} ({min(v):.2f}-{max(v):.2f}), >1 in {sum(x > 1 for x in v)}/{len(v)}")
