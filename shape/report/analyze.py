#!/usr/bin/env python3
"""Summarize the A/B timings of the move to shapes: logs/<tag>.csv -> report/gen/summary.csv and a text table.
Per configuration: median, min, max of the tester's GFlop/s over the timed repetitions of each version,
the relative change of the medians (after/before - 1), and the within-version range ((max-min)/median).
A change is called 'within range' when |change| is not larger than the larger of the two ranges."""
import csv, glob, os, re, statistics as st, sys
T = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLATFORM = {"cpu": "methane-cpu", "ovh": "serotonin-cpu", "mn": "a00+caffeine", "gpu": "guyot", "gpum": "methane-a100"}

def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(T, "logs", "*.csv"))):
        tag = os.path.basename(f)[:-4]
        if tag not in PLATFORM: continue
        for r in csv.DictReader(open(f)):
            r["tag"] = tag; r["platform"] = PLATFORM[tag]; rows.append(r)
    return rows

def checklog(r):
    """The -x run passes when it exits 0 and its log has a CORRECT/PASSED line and no suspicious/FAILED/WRONG line."""
    txt = open(os.path.join(T, "logs", r["tag"], f"{r['config']}-{r['version']}-rcheck.log"), errors="replace").read()
    good = len(re.findall(r"is CORRECT|PASSED", txt, re.I)); bad = len(re.findall(r"suspicious|incorrect|is WRONG|FAILED", txt, re.I))
    return r["rc"] == "0" and good > 0 and bad == 0

def bogus_check(r):
    return False

def summarize(rows):
    cfgs = []
    for r in rows:
        k = (r["platform"], r["stage"], r["config"])
        if k not in cfgs: cfgs.append(k)
    out = []
    for plat, stage, cfg in cfgs:
        d = {"platform": plat, "stage": stage, "config": cfg}
        for v in ("before", "after"):
            rr = [r for r in rows if (r["platform"], r["stage"], r["config"], r["version"]) == (plat, stage, cfg, v)]
            timed = [r for r in rr if r["rep"] != "check"]
            ok = [r for r in timed if r["gflops"] and r["rc"] == "0"]
            g = [float(r["gflops"]) for r in ok]; t = [float(r["time_s"]) for r in ok]
            d[f"n_{v}"] = len(g); d[f"fail_{v}"] = len(timed) - len(ok)
            d[f"med_{v}"] = st.median(g) if g else float("nan")
            d[f"min_{v}"] = min(g) if g else float("nan"); d[f"max_{v}"] = max(g) if g else float("nan")
            d[f"time_{v}"] = st.median(t) if t else float("nan")
            d[f"range_{v}"] = (max(g) - min(g)) / st.median(g) if g else float("nan")
            chk = [r for r in rr if r["rep"] == "check" and not bogus_check(r)]
            d[f"check_{v}"] = "-" if not chk else ("pass" if all(checklog(r) for r in chk) else "FAIL")
        both = d["n_before"] and d["n_after"]
        d["change"] = d["med_after"] / d["med_before"] - 1 if both else float("nan")
        noise = max(d["range_before"], d["range_after"]) if both else float("nan")
        d["verdict"] = "n/a" if not both else ("within range" if abs(d["change"]) <= noise else ("faster" if d["change"] > 0 else "SLOWER"))
        out.append(d)
    return out

if __name__ == "__main__":
    out = summarize(load())
    os.makedirs(os.path.join(T, "report", "gen"), exist_ok=True)
    if out:
        with open(os.path.join(T, "report", "gen", "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    print(f"{'platform':13} {'config':30} {'n':>5} {'before GF/s':>12} {'after GF/s':>12} {'change':>8} {'rng.b':>6} {'rng.a':>6} {'chk b/a':>9} {'fail':>5}  verdict")
    for d in out:
        print(f"{d['platform']:13} {d['config']:30} {d['n_before']:>2}/{d['n_after']:<2} {d['med_before']:12.1f} {d['med_after']:12.1f} {d['change']*100:+7.1f}% {d['range_before']*100:5.1f}% {d['range_after']*100:5.1f}% {d['check_before']:>4}/{d['check_after']:<4} {d['fail_before']}/{d['fail_after']}  {d['verdict']}")
