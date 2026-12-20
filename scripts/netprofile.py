#!/usr/bin/env python3
"""Throughput over time of the sampled two-node dgemm runs (slow2.sh): for every run, from the byte counters that a00 sampled
every 50 ms: when the transfer starts and ends (1% and 99% of the bytes sent), how long that is, the mean rate in between, and
the share of that time the link carried more than 100 MB/s in each direction. Prints one line per run and medians per arm."""
import csv, glob, os, re, statistics as st, sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "slow4"; T = os.path.dirname(os.path.abspath(__file__)); L = os.path.join(T, "logs", TAG)
rows = {(r["arm"], r["rep"]): r for r in csv.DictReader(open(os.path.join(T, "logs", TAG + ".csv"))) if r["phase"] == "sampled" and r["gflops"]}
out = []
for (arm, rep), r in sorted(rows.items(), key=lambda x: (int(x[0][1]), x[0][0])):
    fs = sorted(glob.glob(os.path.join(L, f"gemm-4r-N10000-nb320-sampled-{arm}-r{rep}.net.a00.*")))
    if not fs: continue
    s = [tuple(float(x) for x in l.split()) for l in open(fs[0]) if len(l.split()) == 3]
    t0 = s[0][0]; tx0, rx0 = s[0][2], s[0][1]
    t = [a - t0 for a, _, _ in s]; tx = [c - tx0 for _, _, c in s]; rx = [b - rx0 for _, b, _ in s]
    def span(v):
        tot = v[-1]; a = next(i for i, x in enumerate(v) if x >= 0.01 * tot); b = next(i for i, x in enumerate(v) if x >= 0.99 * tot)
        return a, b, tot
    a, b, tot = span(tx); ar, br, totr = span(rx)
    lo, hi = min(a, ar), max(b, br)
    def busy(v, lo, hi, thr=100e6):   # share of 0.25 s windows in [lo, hi] with more than thr bytes/s
        n = k = 0; i = lo
        while i < hi:
            j = i
            while j < hi and t[j] - t[i] < 0.25: j += 1
            if j > i and t[j] > t[i]:
                n += 1; k += ((v[j] - v[i]) / (t[j] - t[i]) > thr)
            i = max(j, i + 1)
        return k / n if n else 0
    d = dict(arm=arm, rep=int(rep), gflops=float(r["gflops"]), time=float(r["time_s"]), start=t[lo], dur=t[hi] - t[lo], mb_tx=tot / 1e6, mb_rx=totr / 1e6,
             rate_tx=tot / 1e6 / (t[b] - t[a]), rate_rx=totr / 1e6 / (t[br] - t[ar]), sat_tx=busy(tx, lo, hi), sat_rx=busy(rx, lo, hi))
    out.append(d)
    print(f"{arm} r{rep}: {d['gflops']:6.1f} GFlop/s, time {d['time']:.2f} s | transfer {d['dur']:.2f} s ({100 * d['dur'] / d['time']:.0f}% of the run), tx {d['mb_tx']:.0f} MB at {d['rate_tx']:.0f} MB/s, rx {d['mb_rx']:.0f} MB at {d['rate_rx']:.0f} MB/s | link above 100 MB/s: tx {100 * d['sat_tx']:.0f}% rx {100 * d['sat_rx']:.0f}% of the transfer")
print()
for arm in "ONCS":
    g = [d for d in out if d["arm"] == arm]
    if g: print(f"{arm}: n={len(g)} median GFlop/s {st.median(d['gflops'] for d in g):.1f}, time {st.median(d['time'] for d in g):.2f} s, transfer {st.median(d['dur'] for d in g):.2f} s, tx rate {st.median(d['rate_tx'] for d in g):.0f}, rx rate {st.median(d['rate_rx'] for d in g):.0f} MB/s")
if len(out) > 3:
    x = [d["dur"] for d in out]; y = [d["time"] for d in out]; mx, my = st.mean(x), st.mean(y)
    r = sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
    print(f"correlation of the tester's time with the transfer duration over {len(out)} runs: r = {r:.2f}")
    csv.DictWriter(open(os.path.join(T, "logs", TAG + "-net.csv"), "w", newline=""), fieldnames=list(out[0])).writeheader()
    w = csv.DictWriter(open(os.path.join(T, "logs", TAG + "-net.csv"), "a", newline=""), fieldnames=list(out[0])); w.writerows(out)
