#!/usr/bin/env python3
"""Reads logs/<tag>.csv and logs/<tag>/ of the fix jobs (f1.sh, f2.sh, f3.sh) and prints, per configuration and arm:
mean GFlop/s of the timed kernel, sd of a run, change against a reference arm with a permutation test, time from start
to end (the three parts the PTG testers report, or the kernel plus the registration the hook timed for DTD), GPU power
during the run, the -x results and the ctest lines.  usage: fx.py <tag> <reference arm> [--json out.json]"""
import csv, json, os, random, re, statistics as st, sys
T = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def perm(a, b, n=20000, seed=20261221):
    rnd = random.Random(seed); d = abs(st.mean(a) - st.mean(b)); x = list(a) + list(b); k = 0
    for _ in range(n):
        rnd.shuffle(x)
        if abs(st.mean(x[:len(a)]) - st.mean(x[len(a):])) >= d - 1e-12: k += 1
    return k / n
def hook(f):
    """registrations of 16 MiB or more: count, GiB, seconds to register and to unregister"""
    if not os.path.exists(f): return 0, 0.0, 0.0, 0.0
    t = open(f, errors="replace").read()
    reg = [(int(b), float(s)) for b, s in re.findall(r"cudahook register wall [\d.]+ bytes (\d+) flags \d+ seconds ([\d.]+)", t) if int(b) >= 2 ** 24]
    un = [(int(b), float(s)) for b, s in re.findall(r"cudahook unregister wall [\d.]+ bytes (\d+) seconds ([\d.]+)", t) if int(b) >= 2 ** 24]
    return len(reg), sum(b for b, _ in reg) / 2 ** 30, sum(s for _, s in reg), sum(s for _, s in un)
def phases(f):
    m = re.search(r"ENQ&PROG&DEST\s+([\d.]+).*?- ENQ\s+([\d.]+) - DEST\s+([\d.]+)", open(f, errors="replace").read())
    return tuple(float(x) for x in m.groups()) if m else None
def power(f, kernel_s):
    """Power (W, all GPUs of the run) during the kernel, from the 100 ms nvidia-smi samples: the window of kernel_s seconds,
    within the time the memory is reserved on every GPU, in which the mean utilization is highest (as in g8.py)."""
    per = {}
    try:
        for ln in open(f):
            p = [x.strip() for x in ln.split(",")]
            if len(p) < 5: continue
            try:
                h, m, sec = p[0].split()[1].split(":"); per.setdefault(int(p[1]), []).append((int(h) * 3600 + int(m) * 60 + float(sec), float(p[2]), float(p[3]), float(p[4])))
            except (ValueError, IndexError): continue
    except OSError: return float("nan")
    if not per or not kernel_s: return float("nan")
    lo = max(min(t for t, _, mem, _ in v if mem > 0.5 * max(x[2] for x in v)) for v in per.values())
    hi = min(max(t for t, _, mem, _ in v if mem > 0.5 * max(x[2] for x in v)) for v in per.values())
    def window(t0):
        u = [st.mean([x[1] for x in v if t0 <= x[0] < t0 + kernel_s] or [0.0]) for v in per.values()]
        w = [st.mean([x[3] for x in v if t0 <= x[0] < t0 + kernel_s] or [0.0]) for v in per.values()]
        return st.mean(u), sum(w)
    best = None; t0 = lo
    while t0 + kernel_s <= hi + 0.2:
        r = window(t0)
        if best is None or r[0] > best[0]: best = r
        t0 += 0.1
    return (best or window(lo))[1]
def load(tag):
    rows = list(csv.DictReader(open(os.path.join(T, "logs", tag + ".csv")))); out = {"stat": {}, "check": [], "fails": 0}
    for r in rows:
        pre = os.path.join(T, "logs", tag, f"{r['config']}-{r['phase']}-{r['arm']}-r{r['rep']}")
        n, gib, rs, us = hook(pre + ".hook")
        if r["phase"] == "check":
            ok = r["rc"] == "0" and int(r["correct_lines"] or 0) > 0 and int(r["bad_lines"] or 0) == 0
            out["check"].append({"config": r["config"], "g": int(r["ngpu"]), "arm": r["arm"], "ok": ok, "wall": float(r["wall_s"]), "nreg": n, "gib": gib, "reg": rs, "unreg": us,
                                 "gf": float(r["gflops"]) if r["gflops"] else None})
            continue
        if r["rc"] != "0" or not r["gflops"]: out["fails"] += 1; continue
        ph = phases(pre + ".log"); k = float(r["time_s"])
        d = {"gf": float(r["gflops"]), "kernel": k, "e2e": ph[0] if ph else k + rs + us, "reg": rs, "unreg": us, "nreg": n, "gib": gib, "power": power(pre + ".smi", k), "wall": float(r["wall_s"])}
        out["stat"].setdefault((r["config"], int(r["ngpu"])), {}).setdefault(r["arm"], []).append(d)
    return out
def callgraphs(tag):
    """share of the CPU samples (%) while the GPUs compute, per sampled run of f5.sh: flat sums and inclusive entries"""
    out = []
    for r in csv.DictReader(open(os.path.join(T, "logs", tag + ".csv"))):
        if r["phase"] != "cg" or r["rc"] != "0": continue
        pre = os.path.join(T, "logs", tag, f"{r['config']}-cg-{r['arm']}-r{r['rep']}")
        if not os.path.exists(pre + ".sym.txt") or os.path.getsize(pre + ".sym.txt") == 0: continue
        flat = [(float(m.group(1)), m.group(2), m.group(4)) for ln in open(pre + ".sym.txt") for m in [re.match(r"\s*([\d.]+)%\s+(\S+)\s+\[(.)\]\s+(\S+)", ln)] if m]
        fs = lambda pat, col: sum(pc for pc, dso, sym in flat if re.search(pat, (dso, sym)[col]))
        incl = lambda name_: max([float(m.group(1)) for ln in open(pre + ".incl.txt") for m in [re.match(r"\s*([\d.]+)%\s+[\d.]+%\s+\[.\]\s+(\S+)", ln)] if m and m.group(2) == name_] or [0.0])
        samples = 0
        m = re.search(r"\s(\d+) \w+ +\d+ [\d:]+ /tmp/f5", open(pre + ".cg.txt").read())
        e = {"config": r["config"], "arm": r["arm"], "g": int(r["ngpu"]), "rep": int(r["rep"]), "gf": float(r["gflops"]), "bytes": int(m.group(1)) if m else 0,
             "rwlock": fs(r"pthread_rwlock_(rd|un)lock", 1), "query": incl("cudaEventQuery"), "memcpy": incl("cudaMemcpyAsync"), "dgemm": incl("cublasDgemm_v2"),
             "backoff": fs(r"clock_gettime|parsec_device_event_query|__vdso|parsec_cpu_relax", 1) + fs(r"\[vdso\]", 0), "libcuda": fs(r"libcuda\.so", 0),
             "sched": fs(r"parsec_hbbuffer_pop_best|sched_lfq_select|push_in_system_queue", 1), "top": sorted(flat, reverse=True)[:6]}
        out.append(e)
        print(f"{e['config']:26s} {e['arm']} r{e['rep']} {e['gf'] / 1000:6.1f} TF | incl: cudaEventQuery {e['query']:5.1f} cudaMemcpyAsync {e['memcpy']:5.1f} cublasDgemm {e['dgemm']:4.1f} | self: rwlock {e['rwlock']:5.1f} wait {e['backoff']:5.1f} libcuda {e['libcuda']:5.1f} | top {[(round(a, 1), c[:28]) for a, b, c in e['top'][:4]]}")
    return out

def report(tag, ref):
    D = load(tag); res = {"tag": tag, "ref": ref, "configs": [], "checks": D["check"], "fails": D["fails"], "ctest": []}
    print(f"==== {tag}: timed runs (failed: {D['fails']}) ====")
    for (cfg, g), A in D["stat"].items():
        e = {"config": cfg, "g": g, "arms": {}}
        base = [x["gf"] for x in A.get(ref, [])]
        sds = [st.stdev([x["gf"] for x in v]) / st.mean([x["gf"] for x in v]) * 100 for v in A.values() if len(v) > 1]
        e["sd"] = st.mean(sds) if sds else float("nan")
        line = f"{cfg:30s} sd {e['sd']:4.1f}% |"
        for a, v in A.items():
            gf = [x["gf"] for x in v]; mu = st.mean(gf)
            x = {"n": len(v), "gf": mu, "min": min(gf), "max": max(gf), "kernel": st.mean(y["kernel"] for y in v), "e2e": st.mean(y["e2e"] for y in v),
                 "reg": st.mean(y["reg"] for y in v), "unreg": st.mean(y["unreg"] for y in v), "nreg": v[0]["nreg"], "gib": v[0]["gib"], "power": st.mean(y["power"] for y in v), "wall": st.mean(y["wall"] for y in v)}
            if base and a != ref:
                x["chg"] = (mu / st.mean(base) - 1) * 100; x["p"] = perm(gf, base); x["sep"] = min(gf) > max(base) or max(gf) < min(base)
            e["arms"][a] = x
            line += f" {a} n={x['n']} {mu / 1000:6.2f} TF" + (f" ({x['chg']:+5.1f}%, p={x['p']:.2f}{'*' if x['sep'] else ''})" if "chg" in x else "") + f" e2e {x['e2e']:5.1f}s wall {x['wall']:5.1f}s {x['power']:4.0f}W |"
        print(line); res["configs"].append(e)
    print(f"\n==== {tag}: -x runs ====")
    for c in D["check"]:
        print(f"{c['config']:28s} {c['arm']} {'pass' if c['ok'] else 'FAIL'}  run {c['wall']:6.1f} s; {c['nreg']} registrations, {c['gib']:5.1f} GiB, {c['reg']:5.2f} s + {c['unreg']:5.2f} s")
    sm = os.path.join(T, "logs", tag, "summary.txt")
    if os.path.exists(sm):
        res["ctest"] = [ln.strip() for ln in open(sm) if ln.startswith("ctest")]
        print("\n" + "\n".join(res["ctest"]))
    return res
if __name__ == "__main__":
    if sys.argv[2] == "cg": callgraphs(sys.argv[1]); sys.exit(0)
    r = report(sys.argv[1], sys.argv[2])
    if "--json" in sys.argv: json.dump(r, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
