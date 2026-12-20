#!/usr/bin/env python3
"""guyot, 1 to 8 A100s (g8.sh): the three builds and one runtime option, side by side.

Reads ../../logs/g8.csv and ../../logs/g8/ (per run: .log with PaRSEC's device statistics, .stat from perf stat,
.smi from the nvidia-smi sampler; per sampled run: .dso.txt and .sym.txt from perf report).
Prints a text summary; with --tex also writes ../gen/numbers_g8.tex, ../gen/tab_g8*.tex and ../figs/fig_g8.pdf.
Arms: O = master, N = PaRSEC update, S = update with shapes, X = S with device_shift_completion=1.
"""
import os, re, sys, csv, glob, random, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.normpath(os.path.join(HERE, "..", ".."))
GEN = os.path.join(T, "report", "gen")
SETS = {"g8": ("ONSX", [("N", "O"), ("S", "N"), ("S", "O"), ("X", "S")]),      # tag -> arms, pairs (arm, reference)
        "g8f": ("ONAB", [("N", "O"), ("B", "A"), ("A", "O"), ("B", "N")]),
        "g8e": ("DTVZKHBM", [("T", "D"), ("V", "D"), ("Z", "D"), ("K", "D"), ("H", "D"), ("B", "D"), ("M", "D")]),
        "g8c": ("DUQTPKHW", [("U", "D"), ("Q", "D"), ("T", "D"), ("P", "D"), ("K", "D"), ("H", "D"), ("W", "D")])}

def perm(a, b, n=20000):
    rnd = random.Random(20261220); obs = abs(st.mean(a) - st.mean(b)); pool = list(a) + list(b); k = len(a); hit = 0
    for _ in range(n):
        rnd.shuffle(pool)
        if abs(st.mean(pool[:k]) - st.mean(pool[k:])) >= obs - 1e-12: hit += 1
    return hit / n

def unit(x, u):
    return float(x) * {"B": 1, "KB": 2 ** 10, "MB": 2 ** 20, "GB": 2 ** 30, "TB": 2 ** 40}[u.strip()]

def devstats(log):
    """PaRSEC's device_show_statistics table: share of the tasks run by the CPU cores, bytes host->device, device->device, device->host, evictions"""
    txt = open(log, errors="replace").read(); out = {}
    cpu = re.search(r"\|\s*Dev\s+0 \|\s*(\d+) \|\s*([\d.]+) \|.*cpu-cores", txt)
    al = re.search(r"\|All Devs \|\s*(\d+) \|\s*[\d.]+ \|\s*([\d.]+)\s*([KMGT]?B) \|\s*([\d.]+)\s*([KMGT]?B)\(.*?\)\s*\|\s*([\d.]+)\s*([KMGT]?B)\(.*?\)\s*\|\s*([\d.]+)\s*([KMGT]?B) \|\s*([\d.]+)\s*([KMGT]?B)\(.*?\)\s*\|\s*(\d+)\s*\|", txt)
    if not (cpu and al): return None
    out["tasks"] = int(al.group(1)); out["cpu_share"] = float(cpu.group(2))
    out["h2d"] = unit(al.group(4), al.group(5)) / 2 ** 30; out["d2d"] = unit(al.group(6), al.group(7)) / 2 ** 30; out["d2h"] = unit(al.group(10), al.group(11)) / 2 ** 30
    out["evict"] = int(al.group(12))
    # tasks per GPU: the largest count over the mean (1 = the GPUs received the same number of tasks)
    per = [int(x) for x in re.findall(r"\|\s*Dev\s+\d+ \|\s*(\d+) \|[^\n]*cuda\(\d+\)", txt)]
    if per: out["gpu_tasks"] = sum(per); out["imbalance"] = max(per) / (sum(per) / len(per))
    return out

def perfstat(f):
    out = {}
    if not os.path.exists(f): return out
    for ln in open(f):
        p = ln.strip().split(",")
        if len(p) > 3 and p[2] in ("instructions:u", "cycles:u", "instructions:k", "cycles:k", "task-clock", "context-switches"):
            try: out[p[2]] = float(p[0])
            except ValueError: pass
    return out

def smi(f, kernel_s):
    """GPU utilization (%) and power (W) during the kernel, from the 100 ms nvidia-smi samples of one run.

    The GPUs also report activity when PaRSEC reserves their memory at start-up and releases it at the end, so the kernel is
    located as the window of kernel_s seconds, within the time the memory is reserved on every GPU, in which the mean
    utilization is highest. nvidia-smi's utilization is the share of its own sampling period (up to 1 s) in which a kernel
    ran on the GPU, so a window of a few seconds is blurred at both ends and the value is a lower bound."""
    if not os.path.exists(f) or not kernel_s: return None
    per = {}
    for ln in open(f):
        p = [x.strip() for x in ln.split(",")]
        if len(p) < 5: continue
        try:
            h, m, s = p[0].split()[1].split(":"); per.setdefault(int(p[1]), []).append((int(h) * 3600 + int(m) * 60 + float(s), float(p[2]), float(p[3]), float(p[4])))
        except (ValueError, IndexError): continue
    if not per: return None
    lo = max(min(t for t, _, mem, _ in v if mem > 0.5 * max(x[2] for x in v)) for v in per.values())
    hi = min(max(t for t, _, mem, _ in v if mem > 0.5 * max(x[2] for x in v)) for v in per.values())
    def window(t0):
        u = [st.mean([x[1] for x in v if t0 <= x[0] < t0 + kernel_s] or [0.0]) for v in per.values()]
        w = [st.mean([x[3] for x in v if t0 <= x[0] < t0 + kernel_s] or [0.0]) for v in per.values()]
        return st.mean(u), min(u), max(u), sum(w)
    best = None; t0 = lo
    while t0 + kernel_s <= hi + 0.2:
        r = window(t0)
        if best is None or r[0] > best[0]: best = r
        t0 += 0.1
    if best is None: best = window(lo)
    return {"util": best[0], "util_min": best[1], "util_max": best[2], "power": best[3], "window": hi - lo}


def hook(f):
    """proto/cudahook.so: seconds CUDA took to register and unregister host memory, and the bytes registered"""
    out = {}
    if not os.path.exists(f): return out
    for kind, b, sec in re.findall(r"cudahook (register|unregister) wall [\d.]+ bytes (\d+)(?: flags \d+)? seconds ([\d.]+)", open(f).read()):
        out[kind[:5] + "_s"] = out.get(kind[:5] + "_s", 0.0) + float(sec); out[kind[:5] + "_n"] = out.get(kind[:5] + "_n", 0) + 1
        if kind == "register": out["regis_gb"] = out.get("regis_gb", 0.0) + int(b) / 2 ** 30
    return out

def load(tags):
    """stat runs: (config, ngpu) -> arm -> list of runs; and the check rows. tags: 'g8' or 'g8+g8d' (runs pooled)"""
    rows = []
    for tag in tags.split("+"):
        f = os.path.join(T, "logs", tag + ".csv")
        if os.path.exists(f): rows += [dict(r, tag=tag) for r in csv.DictReader(open(f))]
    if not rows: return {}, [], []
    R = {}
    for r in rows:
        if r["phase"] != "stat": continue
        pre = os.path.join(T, "logs", r["tag"], f"{r['config']}-stat-{r['arm']}-r{r['rep']}")
        d = {"ok": r["rc"] == "0" and r["gflops"] != "", "gf": float(r["gflops"]) if r["gflops"] else None, "time": float(r["time_s"]) if r["time_s"] else None}
        if d["ok"]:
            # the PTG testers also print the time before the timed part (taskpool creation and start-up: ENQ) and after it (DEST)
            ph = re.search(r"ENQ&PROG&DEST\s+([\d.]+).*?- ENQ\s+([\d.]+) - DEST\s+([\d.]+)", open(pre + ".log", errors="replace").read())
            if ph: d.update({"total": float(ph.group(1)), "enq": float(ph.group(2)), "dest": float(ph.group(3))})
            d.update(hook(pre + ".hook"))
            # end to end: what the tester reports for the three parts; for DTD, whose tester times one part, the kernel plus the
            # registration the prototype does outside it
            d["e2e"] = d.get("total", d["time"] + d.get("regis_s", 0.0) + d.get("unreg_s", 0.0))
            d.update(perfstat(pre + ".stat")); ds = devstats(pre + ".log")
            if ds: d.update(ds)
            sm = smi(pre + ".smi", d["time"])
            if sm: d.update(sm)
        R.setdefault((r["config"], int(r["ngpu"])), {}).setdefault(r["arm"], []).append(d)
    checks = [(r["config"], r["arm"], r["rc"] == "0" and int(r["correct_lines"] or 0) > 0 and int(r["bad_lines"] or 0) == 0) for r in rows if r["phase"] == "check"]
    return R, checks, rows

def mean(R, c, a, key):
    v = [d[key] for d in R[c].get(a, []) if d["ok"] and key in d]
    return st.mean(v) if v else float("nan")

def compare(R, arms, cmps):
    """per configuration, for the arms it ran at least twice: means, sd of a run, change of the mean and permutation p per pair,
    and, as in the rest of the report, the change of the median with the verdict 'outside' when it exceeds the range of the runs
    of either build"""
    out = []
    for c in R:
        G = {a: [d["gf"] for d in R[c].get(a, []) if d["ok"]] for a in arms}
        G = {a: v for a, v in G.items() if len(v) >= 2}
        fails = sum(1 for a in arms for d in R[c].get(a, []) if not d["ok"])
        if len(G) < 2: continue
        mu = {a: st.mean(G[a]) for a in G}; sd = st.mean(st.stdev(G[a]) / mu[a] for a in G) * 100
        rng = {a: (max(G[a]) - min(G[a])) / st.median(G[a]) * 100 for a in G}
        e = {"c": c, "n": min(len(G[a]) for a in G), "G": G, "mu": mu, "sd": sd, "fails": fails, "cmp": {}}
        for x, y in cmps:
            if x not in G or y not in G: continue
            med = (st.median(G[x]) / st.median(G[y]) - 1) * 100
            e["cmp"][x + y] = {"mean": (mu[x] / mu[y] - 1) * 100, "p": perm(G[y], G[x]), "median": med, "outside": abs(med) > max(rng[x], rng[y])}
        out.append(e)
    return out

def name(c):
    """potrf-8g-N100000-nb1000 -> (kernel, N)"""
    k, _, n = c[0].split("-")[:3]
    return {"potrf": "dpotrf", "gemm": "dgemm", "potrf_dtd": "dpotrf (DTD)"}[k], int(n[1:])

def groups(f):
    # kernel symbols are not readable on guyot (kptr_restrict): addresses from 0xffffffffc0000000 on are loadable modules
    # (the NVIDIA driver is the likely one, not verified), the others the core kernel
    g = {"MKL": 0.0, "kernel": 0.0, "kernel modules": 0.0, "CUDA libraries": 0.0, "matrix generation": 0.0, "PaRSEC and DPLASMA": 0.0, "libc and other": 0.0}; sym_ = {}
    for pc, dso, kind, sym in re.findall(r"^\s*([\d.]+)%\s+(\S+)\s+\[(.)\]\s+(\S+)", open(f).read(), re.M):
        pc = float(pc)
        if kind == "k": g["kernel modules" if re.match(r"0xffffffffc", sym) else "kernel"] += pc
        elif "mkl" in dso or sym.startswith("mkl_"): g["MKL"] += pc
        elif re.search(r"cuda|cublas|cusolver|nvidia", dso, re.I): g["CUDA libraries"] += pc
        elif re.match(r"CORE_dpl|CORE_zpl|dplasma_dpl", sym): g["matrix generation"] += pc
        elif dso.startswith("testing_"): g["PaRSEC and DPLASMA"] += pc; sym_[sym] = sym_.get(sym, 0) + pc
        else: g["libc and other"] += pc
    return g, sym_

def report(tag):
    arms, cmps = SETS[tag.split("+")[0]]; R, checks, rows = load(tag)
    if not R: print(f"no data for {tag}"); return None
    C = compare(R, arms, cmps)
    print(f"\n==== {tag} ====\n{'configuration':30s} {'n':>2s} " + " ".join(f"{a:>9s}" for a in arms) + "   sd% " + " ".join(f"  {x}/{y}    p" for x, y in cmps) + "   (change of the mean, %; * = median change outside the range of the runs)")
    for e in C:
        print(f"{e['c'][0]:30s} {e['n']:2d} " + " ".join(f"{e['mu'][a]:9.1f}" if a in e["mu"] else f"{'-':>9s}" for a in arms) + f" {e['sd']:5.1f} " + " ".join(f"{e['cmp'][x + y]['mean']:+5.1f} {e['cmp'][x + y]['p']:4.2f}{'*' if e['cmp'][x + y]['outside'] else ' '}" if x + y in e["cmp"] else f"{'-':>11s}" for x, y in cmps) + (f"  FAILED RUNS {e['fails']}" if e["fails"] else ""))
    done = {e["c"] for e in C}
    for c in R:
        if c in done: continue
        print(f"{c[0]:30s} " + " ".join(f"{a}: n={len(v)} mean {st.mean(v):.1f} ({min(v):.1f}-{max(v):.1f})" for a in arms for v in [[d['gf'] for d in R[c].get(a, []) if d['ok']]] if v) + f"  failed {sum(1 for a in arms for d in R[c].get(a, []) if not d['ok'])}")
    print("\nprofile per arm (means): GPU busy % during the kernel (lowest-highest GPU) | power W, all GPUs | kernel s | largest GPU task count over the mean | H2D GB | D2D GB | D2H GB | evictions | instr:u 1e9 | instr:k 1e9 | cycles(u+k) 1e9 | ctx-sw 1e3")
    for c in R:
        for a in arms:
            if not R[c].get(a): continue
            g = lambda k: mean(R, c, a, k)
            print(f"{c[0]:30s} {a} util {g('util'):5.1f} ({g('util_min'):.0f}-{g('util_max'):.0f}) W {g('power'):5.0f} ker {g('time'):5.2f} imb {g('imbalance'):4.2f} h2d {g('h2d'):6.1f} d2d {g('d2d'):6.1f} d2h {g('d2h'):6.1f} ev {g('evict'):5.0f} iu {g('instructions:u') / 1e9:7.1f} ik {g('instructions:k') / 1e9:7.1f} cyc {(g('cycles:u') + g('cycles:k')) / 1e9:7.1f} cs {g('context-switches') / 1e3:6.1f}")
    if any("enq" in d for c in R for a in arms for d in R[c].get(a, [])):
        print("\ntime outside the timed part (PTG testers), means, s: before (taskpool creation and start-up) | timed kernel | after (destruction) | share of the kernel in the three")
        for c in R:
            for a in arms:
                if not R[c].get(a) or not any("enq" in d for d in R[c][a]): continue
                g = lambda k: mean(R, c, a, k)
                print(f"{c[0]:30s} {a} before {g('enq'):6.2f} kernel {g('time'):6.2f} after {g('dest'):6.2f} kernel share {g('time') / g('total') * 100:5.1f} %  register {g('regis_s'):6.2f} s for {g('regis_gb'):6.1f} GiB, unregister {g('unreg_s'):6.2f} s")
    print("\nchecks (-x):  " + ", ".join(f"{c} {a} {'pass' if ok else 'FAIL'}" for c, a, ok in checks))
    rec = sorted(glob.glob(os.path.join(T, "logs", tag.split("+")[0], "*-record-*-r1.sym.txt")))
    if rec: print("\nsampled profile (perf record, whole run of dpotrf, matrix generation included): share of samples per group")
    P = {}
    for f in rec:
        g, sym_ = groups(f); b = os.path.basename(f).replace("-r1.sym.txt", ""); cfg, arm = b.rsplit("-record-", 1); P[(cfg, arm)] = (g, sym_)
        print(f"{b:40s} " + " | ".join(f"{k} {v:5.1f}" for k, v in g.items()))
        print(" " * 41 + "top PaRSEC/DPLASMA symbols: " + ", ".join(f"{s_} {p_:.2f}" for s_, p_ in sorted(sym_.items(), key=lambda kv: -kv[1])[:7]))
    return {"R": R, "C": C, "checks": checks, "rows": rows, "P": P, "arms": arms, "cmps": cmps}

def phases(log):
    ph = re.search(r"TIME\(s\)\s+([\d.]+).*?ENQ&PROG&DEST\s+([\d.]+).*?- ENQ\s+([\d.]+) - DEST\s+([\d.]+)", open(log, errors="replace").read())
    return (float(ph.group(1)), float(ph.group(3)), float(ph.group(4))) if ph else None

def bigreg(f):
    """registrations of 16 MB or more in a hook log: (GiB, seconds to register, seconds to unregister)"""
    t = open(f).read() if os.path.exists(f) else ""
    reg = [(int(b) / 2 ** 30, float(x)) for b, x in re.findall(r"cudahook register wall [\d.]+ bytes (\d+) flags \d+ seconds ([\d.]+)", t) if int(b) >= 2 ** 24]
    un = [float(x) for b, x in re.findall(r"cudahook unregister(?:-at-free)? wall [\d.]+ bytes (\d+) seconds ([\d.]+)", t) if int(b) >= 2 ** 24]
    return sum(g for g, _ in reg), sum(x for _, x in reg), sum(un), len(reg)

def share(f, pat, col=0):
    """sum of the first percentage of the lines of a perf report that match pat"""
    if not os.path.exists(f): return float("nan")
    return sum(float(m.group(1)) for ln in open(f) for m in [re.match(r"\s*([\d.]+)%", ln)] if m and re.search(pat, ln))

def detail(tag="g8c"):
    f = os.path.join(T, "logs", tag + ".csv")
    if not os.path.exists(f): return None
    rows = [r for r in csv.DictReader(open(f))]; L = os.path.join(T, "logs", tag); out = {"reg": [], "cg": [], "keep": []}
    print(f"\n==== {tag}: registration of the matrices with CUDA (one run each) ====")
    for r in rows:
        if r["phase"] != "reg" or r["rc"] != "0": continue
        pre = os.path.join(L, f"{r['config']}-reg-{r['arm']}-r{r['rep']}"); ph = phases(pre + ".log"); gib, rs, us, n = bigreg(pre + ".hook")
        if not ph or not gib: continue
        e = {"config": r["config"], "g": int(r["ngpu"]), "gib": gib, "reg": rs, "unreg": us, "kernel": ph[0], "enq": ph[1], "dest": ph[2], "n": n}; out["reg"].append(e)
        print(f"{e['config']:26s} {e['g']} GPUs {gib:6.1f} GiB in {n} call(s): register {rs:6.2f} s ({rs / gib * 1000:5.0f} ms/GiB) of {ph[1]:6.2f} s before the kernel; unregister {us:5.2f} s ({us / gib * 1000:4.0f} ms/GiB) of {ph[2]:5.2f} s after; kernel {ph[0]:6.2f} s")
    print(f"\n==== {tag}: call graphs while the GPUs compute: share of the CPU samples ====")
    for r in rows:
        if r["phase"] != "cg" or r["rc"] != "0": continue
        pre = os.path.join(L, f"{r['config']}-cg-{r['arm']}-r{r['rep']}")
        if not os.path.exists(pre + ".sym.txt") or os.path.getsize(pre + ".sym.txt") == 0: print(f"{r['config']} {r['arm']}: no samples"); continue
        # flat profile (dso, symbol; the 200 largest entries) and the inclusive share of the functions of interest
        flat = [(float(m.group(1)), m.group(2), m.group(4)) for ln in open(pre + ".sym.txt") for m in [re.match(r"\s*([\d.]+)%\s+(\S+)\s+\[(.)\]\s+(\S+)", ln)] if m]
        fs = lambda pat, col: sum(pc for pc, dso, sym in flat if re.search(pat, (dso, sym)[col]))
        incl = lambda name_: max([float(m.group(1)) for ln in open(pre + ".incl.txt") for m in [re.match(r"\s*([\d.]+)%\s+[\d.]+%\s+\[.\]\s+(\S+)", ln)] if m and m.group(2) == name_] or [0.0])
        e = {"config": r["config"], "arm": r["arm"], "g": int(r["ngpu"]), "gf": float(r["gflops"]), "listed": sum(pc for pc, _, _ in flat),
             "rwlock": fs(r"pthread_rwlock_(rd|un)lock", 1), "query": incl("cudaEventQuery"), "memcpy": incl("cudaMemcpyAsync"), "dgemm": incl("cublasDgemm_v2"),
             "libcuda": fs(r"libcuda\.so", 0), "kernel": fs(r"^\[unknown\]$|kernel", 0), "tester": fs(r"^testing_", 0),
             "queues": fs(r"parsec_hbbuffer_pop_best|sched_lfq_select|push_in_system_queue", 1)}
        out["cg"].append(e)
        print(f"{e['config']:26s} {e['arm']} {e['gf'] / 1000:6.1f} TFlop/s | inclusive: cudaEventQuery {e['query']:5.1f}, cudaMemcpyAsync {e['memcpy']:5.1f}, cublasDgemm {e['dgemm']:4.1f} | self: rwlock {e['rwlock']:5.1f}, libcuda {e['libcuda']:5.1f}, kernel {e['kernel']:5.1f}, tester {e['tester']:5.1f} (scheduler queues {e['queues']:5.1f}) | listed {e['listed']:5.1f}")
    print(f"\n==== {tag}: -x runs: registrations per run (several taskpools use the same matrix) ====")
    for r in rows:
        if r["phase"] != "check": continue
        pre = os.path.join(L, f"{r['config']}-check-{r['arm']}-r{r['rep']}"); gib, rs, us, n = bigreg(pre + ".hook")
        ok = r["rc"] == "0" and int(r["correct_lines"] or 0) > 0 and int(r["bad_lines"] or 0) == 0
        reused = len(re.findall(r"register reused", open(pre + ".hook").read())) if os.path.exists(pre + ".hook") else 0
        out["keep"].append({"config": r["config"], "arm": r["arm"], "ok": ok, "n": n, "gib": gib, "reg": rs, "unreg": us, "reused": reused, "wall": float(r["wall_s"])})
        print(f"{r['config']:26s} {r['arm']} {'pass' if ok else 'FAIL'}: {n} registrations, {gib:6.1f} GiB, {rs:5.2f} s to register, {us:5.2f} s to unregister, {reused} reused; run {r['wall_s']} s")
    return out

A1 = report("g8"); A = report("g8+g8d"); D3 = report("g8c"); DT = detail("g8c"); E = report("g8e"); F = report("g8f"); DF = detail("g8f")


if "--tex" not in sys.argv: sys.exit(0)
if not (A and D3 and DT and E and F and DF): sys.exit("--tex needs the logs of g8, g8c, g8e and g8f")
# ---------------------------------------------------------------- LaTeX: gen/numbers_g8.tex, gen/tab_g8*.tex
M = {}
def m(k, v): M[k] = v
def sg(x, d=1): return f"{x:+.{d}f}".replace("-", "$-$").replace("+", "$+$") if abs(x) >= 0.5 * 10 ** -d else f"{0:.{d}f}"
def pm(x, d=1): return f"${x:+.{d}f}$" if abs(x) >= 0.5 * 10 ** -d else f"{0:.{d}f}"   # for running text, as the other generators write it
def tf(x, d=2): return f"{x / 1000:.{d}f}"
def pf(p): return "<0.01" if p < 0.005 else f"={p:.2f}"   # used as $p\GeAllGemmEightP$
star = lambda e, k: "$^\\ast$" if e["cmp"][k]["p"] <= 0.05 else ""
def kern(c): k, n = name(c); return f"\\code{{{k.split()[0]}}}{' (DTD)' if 'DTD' in k else ''}", n
def write(fn, L): open(os.path.join(GEN, fn), "w").write("\n".join(L) + "\n")
NUM = {1: "One", 2: "Two", 4: "Four", 8: "Eight"}

# ---- 1. the three builds and shift_completion, one to eight GPUs (g8, with the further runs of g8d pooled in)
R, C = A["R"], A["C"]; L = []; last = None
for e in C:
    k, n = kern(e["c"]); g = e["c"][1]
    if last and last != k: L.append("\\addlinespace")
    last = k
    L.append(f"{k} & {g} & {n} & {e['n']} & " + " & ".join(tf(e["mu"][a]) for a in "ONSX") + f" & {e['sd']:.1f} & " + " & ".join(sg(e["cmp"][x]["mean"]) + star(e, x) for x in ("NO", "SN", "SO", "XS")) + "\\\\")
write("tab_g8.tex", L)
ptg = [e for e in C if "dtd" not in e["c"][0]]; dtd = [e for e in C if "dtd" in e["c"][0]]
m("GeConfigs", len(C)); m("GeConfigsPtg", len(ptg)); m("GeConfigsDtd", len(dtd)); m("GeRunsMin", min(e["n"] for e in C)); m("GeRunsMax", max(e["n"] for e in C))
m("GeRunsTotal", sum(len(e["G"][a]) for e in C for a in "ONSX")); m("GeFails", sum(e["fails"] for e in C))
for key, lab in (("NO", "Upd"), ("SN", "Sh"), ("SO", "Both"), ("XS", "Opt")):
    for grp, sel in (("", C), ("Ptg", ptg), ("Dtd", dtd)):
        mu = [e["cmp"][key]["mean"] for e in sel]
        m(f"Ge{lab}{grp}Min", pm(min(mu))); m(f"Ge{lab}{grp}Max", pm(max(mu))); m(f"Ge{lab}{grp}PSmall", sum(1 for e in sel if e["cmp"][key]["p"] <= 0.05))
        m(f"Ge{lab}{grp}Outside", sum(1 for e in sel if e["cmp"][key]["outside"]))
m("GeTests", 3 * len(C)); m("GePSmall", sum(1 for e in C for k in ("NO", "SN", "SO") if e["cmp"][k]["p"] <= 0.05))
m("GeSdPtgMin", f"{min(e['sd'] for e in ptg):.1f}"); m("GeSdPtgMax", f"{max(e['sd'] for e in ptg):.1f}"); m("GeSdDtdMin", f"{min(e['sd'] for e in dtd):.1f}"); m("GeSdDtdMax", f"{max(e['sd'] for e in dtd):.1f}")
by = {e["c"][0]: e for e in C}
# what five runs showed for the two comparisons that were run again
C1 = {e["c"][0]: e for e in A1["C"]}
for lab, cfg, key in (("DtdOne", "potrf_dtd-1g-N30000-nb1000", "NO"), ("GemmEight", "gemm-8g-N60000-nb1000", "NO")):
    m(f"GeFirst{lab}", pm(C1[cfg]["cmp"][key]["mean"])); m(f"GeFirst{lab}P", pf(C1[cfg]['cmp'][key]['p'])); m(f"GeFirst{lab}N", C1[cfg]["n"])
    m(f"GeAll{lab}", pm(by[cfg]["cmp"][key]["mean"])); m(f"GeAll{lab}P", pf(by[cfg]['cmp'][key]['p'])); m(f"GeAll{lab}N", by[cfg]["n"])
    m(f"GeAll{lab}Both", pm(by[cfg]["cmp"]["SO"]["mean"])); m(f"GeAll{lab}BothP", pf(by[cfg]['cmp']['SO']['p']))
    m(f"GeAll{lab}Sh", pm(by[cfg]["cmp"]["SN"]["mean"])); m(f"GeAll{lab}ShP", pf(by[cfg]['cmp']['SN']['p']))
iu = lambda e, a: mean(R, e["c"], a, "instructions:u"); cs = lambda e, a: mean(R, e["c"], a, "context-switches")
d = [(cs(e, "X") / cs(e, "S") - 1) * 100 for e in ptg]; m("GeCsOptMin", f"{min(d):.0f}"); m("GeCsOptMax", f"{max(d):.0f}")
util = [mean(R, e["c"], a, "util") for e in ptg for a in "ONS"]; m("GeUtilPtgMin", f"{min(util):.0f}"); m("GeUtilPtgMax", f"{max(util):.0f}")
util = [mean(R, e["c"], "S", "util") for e in dtd]; m("GeUtilDtdMin", f"{min(util):.0f}"); m("GeUtilDtdMax", f"{max(util):.0f}")
m("GeEvictions", int(sum(mean(R, e["c"], a, "evict") for e in C for a in "ONSX")))
chk = A["checks"]; m("GeCheckRuns", len(chk)); m("GeCheckPass", sum(1 for _, _, ok in chk if ok))
for g in (1, 2, 4, 8):
    e = by.get(f"potrf-{g}g-N80000-nb1000")
    if e: m(f"GePotrf{NUM[g]}", tf(e["mu"]["S"], 1)); m(f"GePotrf{NUM[g]}Speedup", f"{e['mu']['S'] / by['potrf-1g-N80000-nb1000']['mu']['S']:.1f}")
for g, n in ((1, 30000), (8, 80000)):
    m(f"GeDtd{NUM[g]}", tf(by[f"potrf_dtd-{g}g-N{n}-nb1000"]["mu"]["S"], 1))
m("GeDtdImbalance", f"{mean(R, by['potrf_dtd-8g-N80000-nb1000']['c'], 'S', 'imbalance'):.1f}")

# ---- 2. where the time of a run goes (shapes build): the kernel, and CUDA's registration before and after it
L = []; last = None
for e in C:
    c = e["c"]; k, n = kern(c); g = c[1]; f = lambda key: mean(R, c, "S", key)
    if last and last != k: L.append("\\addlinespace")
    last = k
    if "enq" in R[c]["S"][0]:
        gib = f("h2d") if "potrf" in c[0] else 3 * n * n * 8 / 2 ** 30
        L.append(f"{k} & {g} & {n} & {gib:.0f} & {f('enq'):.1f} & {f('time'):.1f} & {f('dest'):.1f} & {f('time') / f('total') * 100:.0f} & {f('enq') / gib * 1000:.0f} & {f('util'):.0f} & {f('power') / g:.0f} & {f('d2d'):.0f}\\\\")
    else:
        L.append(f"{k} & {g} & {n} & {f('h2d'):.0f} & -- & {f('time'):.1f} & -- & 100 & -- & {f('util'):.0f} & {f('power') / g:.0f} & {f('d2d'):.0f}\\\\")
big = [x for x in DT["reg"]]
write("tab_g8time.tex", L)
for x in DT["reg"]:
    if x["config"].startswith("potrf") and "N80000" in x["config"]:
        m(f"GrMsPerGib{NUM[x['g']]}", f"{x['reg'] / x['gib'] * 1000:.0f}"); m(f"GrUnMsPerGib{NUM[x['g']]}", f"{x['unreg'] / x['gib'] * 1000:.0f}")
        m(f"GrReg{NUM[x['g']]}", f"{x['reg']:.1f}"); m(f"GrUnreg{NUM[x['g']]}", f"{x['unreg']:.1f}"); m(f"GrKernel{NUM[x['g']]}", f"{x['kernel']:.1f}"); m(f"GrEnq{NUM[x['g']]}", f"{x['enq']:.2f}"); m(f"GrRegExact{NUM[x['g']]}", f"{x['reg']:.2f}")
        m(f"GrTotal{NUM[x['g']]}", f"{x['enq'] + x['kernel'] + x['dest']:.1f}"); m("GrGib", f"{x['gib']:.1f}")
x = [x for x in DT["reg"] if x["config"].startswith("gemm-8g")][0]
m("GrGemmReg", f"{x['reg']:.1f}"); m("GrGemmUnreg", f"{x['unreg']:.1f}"); m("GrGemmKernel", f"{x['kernel']:.1f}"); m("GrGemmGib", f"{x['gib']:.0f}"); m("GrGemmShare", f"{x['kernel'] / (x['enq'] + x['kernel'] + x['dest']) * 100:.0f}")
# the largest problem, from the run profiled with call graphs
pre = os.path.join(T, "logs", "g8c", "potrf-8g-N160000-nb1000-cg-D-r1"); ph = phases(pre + ".log")
m("GrBigKernel", f"{ph[0]:.1f}"); m("GrBigEnq", f"{ph[1]:.1f}"); m("GrBigDest", f"{ph[2]:.1f}"); m("GrBigGib", f"{bigreg(pre + '.hook')[0]:.0f}")
m("GrBigTf", tf([x for x in DT["cg"] if x["config"].startswith("potrf-8g-N160000")][0]["gf"], 0)); m("GrBigPerGpu", f"{[x for x in DT['cg'] if x['config'].startswith('potrf-8g-N160000')][0]['gf'] / 8000:.1f}")

# ---- 3. call graphs of the kernel
lab = {"D": "defaults", "Q": "2\\,$\\mu$s wait", "P": "matrix registered"}; L = []
for x in DT["cg"]:
    k, n = kern((x["config"], x["g"]))
    L.append(f"{k} & {x['g']} & {n} & {lab[x['arm']]} & {x['gf'] / 1000:.1f} & {x['query']:.0f} & {x['rwlock']:.0f} & {x['memcpy']:.0f} & {x['queues']:.0f}\\\\")
write("tab_g8cg.tex", L)
cg = {(x["config"].rsplit("-nb", 1)[0], x["arm"]): x for x in DT["cg"]}
v = [x["rwlock"] for (c, a), x in cg.items() if a == "D" and x["g"] == 8 and "dtd" not in c]; m("GcLockEightMin", f"{min(v):.0f}"); m("GcLockEightMax", f"{max(v):.0f}")
v = [x["rwlock"] for (c, a), x in cg.items() if a == "D" and x["g"] == 1]; m("GcLockOneMin", f"{min(v):.0f}"); m("GcLockOneMax", f"{max(v):.0f}")
v = [x["rwlock"] for (c, a), x in cg.items() if a == "Q"]; m("GcLockWaitMin", f"{min(v):.0f}"); m("GcLockWaitMax", f"{max(v):.0f}")
m("GcDtdMemcpy", f"{cg[('potrf_dtd-8g-N80000', 'D')]['memcpy']:.0f}"); m("GcDtdMemcpyPinned", f"{cg[('potrf_dtd-8g-N80000', 'P')]['memcpy']:.0f}")
m("GcDtdQueues", f"{cg[('potrf_dtd-8g-N80000', 'D')]['queues']:.0f}")

# ---- 4. candidates (g8c, g8e): change of the kernel's GFlop/s against the defaults of the same job, and of the time end to end
cand = {"U": "no registration", "P": "matrix registered", "K": "skew 0", "H": "skew 100", "W": "window 2000", "Q": "wait 2\\,$\\mu$s", "B": "32 cores", "M": "4 streams"}
chk = {}
for c_, a, ok in D3["checks"] + E["checks"]: chk.setdefault(a, []).append(ok)
def crow(e, x, RR):
    c = e["c"]; k, n = kern(c); cm = e["cmp"][x + "D"]; t0 = mean(RR, c, "D", "e2e"); t1 = mean(RR, c, x, "e2e")
    return f"{cand[x]} & {k} & {c[1]} & {n} & {e['n']} & {tf(e['mu']['D'], 1)} & {tf(e['mu'][x], 1)} & {sg(cm['mean'])}{star(e, x + 'D')} & {t0:.1f} & {t1:.1f} & {sg((t1 / t0 - 1) * 100, 0)}\\\\"
L = []
for x in "UP":
    for e in D3["C"]:
        if x + "D" in e["cmp"]: L.append(crow(e, x, D3["R"]))
    L.append("\\addlinespace")
for e in D3["C"]:
    if "dtd" in e["c"][0]:
        for x in "KHWQ":
            if x + "D" in e["cmp"]: L.append(crow(e, x, D3["R"]))
L.append("\\addlinespace")
for e in E["C"]:
    for x in "KHBM":
        if x + "D" in e["cmp"]: L.append(crow(e, x, E["R"]))
write("tab_g8cand.tex", L)
d3 = {e["c"][0]: e for e in D3["C"]}; e3 = {e["c"][0]: e for e in E["C"]}
for lab_, cfg in (("PotrfEight", "potrf-8g-N100000-nb1000"), ("GemmEight", "gemm-8g-N60000-nb1000"), ("PotrfOne", "potrf-1g-N80000-nb1000"), ("GemmOne", "gemm-1g-N30000-nb1000")):
    e = d3[cfg]; t0 = mean(D3["R"], e["c"], "D", "e2e"); t1 = mean(D3["R"], e["c"], "U", "e2e")
    m(f"GuKernel{lab_}", pm(e["cmp"]["UD"]["mean"], 0)); m(f"GuTotalD{lab_}", f"{t0:.1f}"); m(f"GuTotalU{lab_}", f"{t1:.1f}"); m(f"GuTotal{lab_}", pm((t1 / t0 - 1) * 100, 0)); m(f"GuN{lab_}", e["n"])
    m(f"GuTfD{lab_}", tf(e["mu"]["D"], 1)); m(f"GuTfU{lab_}", tf(e["mu"]["U"], 1))
for lab_, cfg in (("Eight", "potrf_dtd-8g-N80000-nb1000"), ("Four", "potrf_dtd-4g-N60000-nb1000"), ("One", "potrf_dtd-1g-N30000-nb1000")):
    e = d3[cfg]; t0 = mean(D3["R"], e["c"], "D", "e2e"); t1 = mean(D3["R"], e["c"], "P", "e2e")
    m(f"GpKernel{lab_}", pm(e["cmp"]["PD"]["mean"], 0)); m(f"GpTfD{lab_}", tf(e["mu"]["D"], 1)); m(f"GpTfP{lab_}", tf(e["mu"]["P"], 1)); m(f"GpTotalD{lab_}", f"{t0:.1f}"); m(f"GpTotalP{lab_}", f"{t1:.1f}"); m(f"GpN{lab_}", e["n"])
    m(f"GpAllAbove{lab_}", "yes" if min(e["G"]["P"]) > max(e["G"]["D"]) else "no")
e = d3["potrf_dtd-8g-N80000-nb1000"]; v = [e["cmp"][x + "D"]["mean"] for x in "KHWQ"]; m("GdOptMin", pm(min(v))); m("GdOptMax", pm(max(v))); m("GdSd", f"{e['sd']:.1f}")
v = [(e["cmp"][x + "D"]["mean"], e["cmp"][x + "D"]["p"]) for e in E["C"] for x in "KHBM" if x + "D" in e["cmp"]]
m("GoMin", pm(min(a for a, _ in v))); m("GoMax", pm(max(a for a, _ in v))); m("GoPSmall", sum(1 for _, p_ in v if p_ <= 0.05)); m("GoTests", len(v)); m("GoRuns", min(e["n"] for e in E["C"] if "KD" in e["cmp"]))

# ---- 5. the wait after a poll: 2 us (g8c) and 10, 30, 100 us (g8e), each against the defaults of its own job
L = []; best = []
for e in E["C"]:
    if "TD" not in e["cmp"] and "VD" not in e["cmp"]: continue
    c = e["c"]; k, n = kern(c); q = d3.get(c[0]); cells = [sg(q["cmp"]["QD"]["mean"]) + star(q, "QD") if q and "QD" in q["cmp"] else "--"]
    for x in "TVZ": cells.append(sg(e["cmp"][x + "D"]["mean"]) + star(e, x + "D") if x + "D" in e["cmp"] else "--")
    L.append(f"{k} & {c[1]} & {n} & {e['n']} & {tf(e['mu']['D'], 1)} & {e['sd']:.1f} & " + " & ".join(cells) + "\\\\")
    for x in "TVZ":
        if x + "D" in e["cmp"]: best.append((e["cmp"][x + "D"]["mean"], e["cmp"][x + "D"]["p"], x, c[0]))
write("tab_g8poll.tex", L)
for kname in ("gemm", "potrf"):
    for x, us in (("T", "Ten"), ("V", "Thirty"), ("Z", "Hundred")):
        v = [b[0] for b in best if b[2] == x and b[3].startswith(kname + "-")]
        if v: m(f"Gw{kname.capitalize()}{us}Min", pm(min(v))); m(f"Gw{kname.capitalize()}{us}Max", pm(max(v))); m(f"Gw{kname.capitalize()}{us}MinAbs", f"{abs(min(v)):.0f}"); m(f"Gw{kname.capitalize()}{us}MaxAbs", f"{abs(max(v)):.0f}")
for g in (1, 2, 4, 8):
    cfg = [c for c in e3 if c.startswith(f"gemm-{g}g") and "opt" not in c]
    if cfg:
        e = e3[cfg[0]]
        for x, us in (("T", "Ten"), ("V", "Thirty"), ("Z", "Hundred")):
            if x + "D" in e["cmp"]: m(f"GwGemm{NUM[g]}{us}", pm(e["cmp"][x + "D"]["mean"])); m(f"GwGemm{NUM[g]}{us}P", f"{e['cmp'][x + 'D']['p']:.2f}")
m("GwRuns", min(e["n"] for e in E["C"] if "TD" in e["cmp"]))
for g in (1, 2, 4, 8):   # GPU power during the dgemm kernel, defaults and a wait of 10 us
    cfg = [c for c in e3 if c.startswith(f"gemm-{g}g") and "opt" not in c]
    if cfg:
        c = e3[cfg[0]]["c"]; w0 = mean(E["R"], c, "D", "power"); w1 = mean(E["R"], c, "T", "power")
        m(f"GwPower{NUM[g]}D", f"{w0 / g:.0f}"); m(f"GwPower{NUM[g]}T", f"{w1 / g:.0f}"); m(f"GwPower{NUM[g]}", pm((w1 / w0 - 1) * 100, 0))
v = [e["cmp"]["MD"]["mean"] for e in E["C"] if "MD" in e["cmp"]]; m("GoStreamsMin", pm(min(v))); m("GoStreamsMax", pm(max(v)))
v = [e["cmp"][x + "D"]["mean"] for e in E["C"] for x in "KHB" if x + "D" in e["cmp"]]; m("GoRestMin", pm(min(v))); m("GoRestMax", pm(max(v)))

# ---- 6. registrations kept between taskpools (-x run of dpotrf on eight GPUs), and the checks of every candidate
K = [x for x in DT["keep"] if x["config"].startswith("potrf-8g")]
for a, lab_ in (("D", "Default"), ("R", "Kept"), ("U", "None")):
    v = [x for x in K if x["arm"] == a]
    m(f"Gk{lab_}Regs", v[0]["n"]); m(f"Gk{lab_}RegS", f"{st.mean(x['reg'] for x in v):.1f}"); m(f"Gk{lab_}UnregS", f"{st.mean(x['unreg'] for x in v):.1f}"); m(f"Gk{lab_}Wall", f"{st.mean(x['wall'] for x in v):.1f}"); m(f"Gk{lab_}Runs", len(v))
allchk = [(c_, a, ok) for c_, a, ok in D3["checks"] + E["checks"]]
m("GcandCheckRuns", len(allchk)); m("GcandCheckPass", sum(1 for _, _, ok in allchk if ok))
m("GcandRuns", sum(len(v) for RR in (D3["R"], E["R"]) for c in RR for v in RR[c].values())); m("GcandFails", sum(e["fails"] for e in D3["C"] + E["C"]))
# ---- 7. dgemm on eight GPUs, master and update, each with and without a wait of 10 us after a poll (g8f)
e = F["C"][0]; m("GfN", e["n"]); m("GfFails", e["fails"]); m("GfSd", f"{e['sd']:.1f}")
for a, lab_ in (("O", "Master"), ("N", "Update"), ("A", "MasterWait"), ("B", "UpdateWait")): m(f"GfTf{lab_}", tf(e["mu"][a], 1))
for key, lab_ in (("NO", "Upd"), ("BA", "UpdWait"), ("AO", "WaitMaster"), ("BN", "WaitUpdate")): m(f"Gf{lab_}", pm(e["cmp"][key]["mean"])); m(f"Gf{lab_}P", pf(e["cmp"][key]["p"]))
for a, lab_ in (("O", "Master"), ("N", "Update")):
    v = [x for x in DF["cg"] if x["arm"] == a]
    m(f"GfLock{lab_}", "--" if not v else f"{st.mean(x['rwlock'] for x in v):.0f}"); m(f"GfPoll{lab_}", "--" if not v else f"{st.mean(x['query'] for x in v):.0f}"); m(f"GfCg{lab_}Runs", len(v))
with open(os.path.join(GEN, "numbers_g8.tex"), "w") as f:
    f.write("% generated by scripts/g8.py from logs/g8*.csv and logs/g8*/ ; do not edit\n")
    for k, v in M.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"\nwrote {len(M)} macros and the tables to {GEN}")
