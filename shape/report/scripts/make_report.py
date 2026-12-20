#!/usr/bin/env python3
"""Turn the logs of build-jdf-shape/logs into the numbers, tables and figure of the report.

Inputs (../../logs relative to this script):
  cpu.csv, mn.csv, mnb.csv, gpum.csv, gpu.csv        A/B timings (one row per run), written by common.sh:onerun
  {cpu,dbg,gpum,gpu}/summary.txt, */ctest-*.log      test suites
  cov/recv-*.txt, cov/summary.txt                    receives sized by a shape that the tests exercise (instrumented build)
  cmp_groups-*.txt                                   datatype groups of the generated code, before against after
  build-*.rev, build-cuda-{before,after}.log         provenance and build output
Outputs: ../gen/*.tex, ../gen/summary.csv, ../figs/fig_change.pdf (+ .png preview)
"""
import os, re, sys, glob, csv
HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.normpath(os.path.join(HERE, "..", ".."))
LOGS = os.path.join(T, "logs"); GEN = os.path.join(T, "report", "gen"); FIGS = os.path.join(T, "report", "figs")
os.makedirs(GEN, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
sys.path.insert(0, os.path.join(T, "report")); import analyze

def tex(s):
    return s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("#", "\\#").replace("&", "\\&")

macros = {}
def m(name, value):
    assert name.isalpha(), name
    macros[name] = str(value)

def pct(x, nd=1):
    """+1.2 / -3.2 with a real minus sign"""
    return f"${x:+.{nd}f}$"

def read(*p):
    f = os.path.join(LOGS, *p)
    return open(f, errors="replace").read() if os.path.exists(f) else ""

# ---------------------------------------------------------------- provenance
for v, key in (("before", "Before"), ("after", "After")):
    rev = read(f"build-cuda-{v}.rev")
    m(f"Src{key}", re.search(r"^src (\w{8})", rev, re.M).group(1)); m(f"Parsec{key}", re.search(r"^parsec (\w{8})", rev, re.M).group(1))
    assert re.search(r"^src-diff\s*$", rev, re.M) and re.search(r"^parsec-diff\s*$", rev, re.M), "build from a modified tree"

# ---------------------------------------------------------------- build output
def warnset(v):
    out = {}
    for line in read(f"build-cuda-{v}.log").splitlines():
        if "warning" not in line.lower(): continue
        line = re.sub(r"/home/qcao3/dplasma/build-(parsec-bump|jdf-shape)/(src-after|src-before|src|cuda-after|cuda-before)/", "", line)
        line = re.sub(r":\d+(:\d+)?:", ":", line)
        out[line] = out.get(line, 0) + 1
    return out
wb, wa = warnset("before"), warnset("after")
isdep = lambda k: "deprecated (used by" in k
isparsec = lambda k: "parsec/parsec/" in k or k.startswith("parsec/")
for v, key, w in (("before", "Before", wb), ("after", "After", wa)):
    m(f"Deprec{key}", sum(n for k, n in w.items() if isdep(k) and not isparsec(k)))
    m(f"Deprec{key}Parsec", sum(n for k, n in w.items() if isdep(k) and isparsec(k)))
    m(f"Warn{key}", sum(n for k, n in w.items() if not isdep(k)))
m("WarnNew", len([k for k in wa if k not in wb and not isdep(k)])); m("WarnGone", len([k for k in wb if k not in wa and not isdep(k)]))
# the conversion: classes of dependencies in the tree before (tools/to_shape.py --check), and the size of the diff
import subprocess
SRCB = os.path.join(T, "src-before", "src"); SRCA = os.path.join(T, "src-after", "src")
jdfs = sorted(glob.glob(os.path.join(SRCB, "*.jdf")))
chk = subprocess.run([sys.executable, os.path.join(T, "tools", "to_shape.py"), "--check"] + jdfs, capture_output=True, text=True).stdout
mm = re.search(r"files:\s+(\d+)\s+dependencies:\s+(\d+)\s+(.*)", chk); assert mm, chk
m("JdfConverted", mm.group(1)); m("DepsConverted", f"{int(mm.group(2)):,}".replace(",", "{,}"))
for k, n in re.findall(r"([A-G])=(\d+)", mm.group(3)): m(f"Class{k}", f"{int(n):,}".replace(",", "{,}"))
m("JdfTotal", len(jdfs))
chk2 = subprocess.run([sys.executable, os.path.join(T, "tools", "to_shape.py"), "--check"] + sorted(glob.glob(os.path.join(SRCA, "*.jdf"))), capture_output=True, text=True).stdout
left = int(re.search(r"dependencies:\s+(\d+)", chk2).group(1))   # dependencies that still carry a deprecated property
m("KeywordsLeft", left)
st_ = subprocess.run(["git", "-C", os.path.join(T, "src-after"), "show", "--shortstat", "--format=", "HEAD"], capture_output=True, text=True).stdout
mm = re.search(r"(\d+) files changed, (\d+) insertions\(\+\), (\d+) deletions", st_); m("DiffFiles", mm.group(1)); m("DiffIns", f"{int(mm.group(2)):,}".replace(",", "{,}")); m("DiffDel", f"{int(mm.group(3)):,}".replace(",", "{,}"))
for tag, key in (("sd", "Grp"), ("sdcz", "GrpAll")):
    g = re.search(r"files (\d+)\s+flows x directions (\d+)\s+dependencies (\d+)\s+datatype groups (\d+) -> (\d+)\s+partition changed (\d+)\s+only the order changed (\d+)", read(f"cmp_groups-{tag}.txt"))
    m(f"Have{key}", 1 if g else 0)
    if g:
        for name, val in zip(("Files", "Flows", "Deps", "Before", "After", "Changed", "Order"), g.groups()): m(f"{key}{name}", f"{int(val):,}".replace(",", "{,}"))
# receives that a shape sizes, as the instrumented build logs them: "<n> SHAPE_RECV|<jdf>, line N: ...|bytes=B|esize=E|countset=C|parent"
RECV = re.compile(r"\s*(\d+) SHAPE_RECV\|(.*)\|bytes=(\d+)\|esize=(-?\d+)\|countset=(\d)\|(\w+)$")
def recv(tag, fname):
    out = {}; txt = read(tag, fname)
    for line in txt.splitlines():
        g = RECV.match(line); assert g, line
        out.setdefault(g.group(2), []).append((int(g.group(1)), int(g.group(3)), int(g.group(4))))
    return out
fmt = lambda n: f"{n:,}".replace(",", "{,}")
rc_, rx_ = recv("cov-cpu", "recv-ctest.txt"), recv("cov-cpu", "recv-extra.txt")
m("HaveCov", 1 if rc_ else 0)
if rc_:
    allr = {k: list(v) for k, v in rc_.items()}
    for k, v in rx_.items(): allr.setdefault(k, []).extend(v)
    # receive dependencies with a shape whose input comes from a task, in the generated code of the instrumented build (precision d)
    sys.path.insert(0, os.path.join(T, "tools")); import jdfdeps
    sites = set()
    for f in sorted(glob.glob(os.path.join(T, "cpu-cov", "src", "*.c"))):
        import gencmp; j = gencmp.jdf_of(f)
        if not j: continue
        dl = {d.line: d for d in jdfdeps.deps_of(j)[1]}
        for w, ln in re.findall(r'parsec_dep_wire_receive\(&data->wire, &__parsec_dep_spec\.data, \w+, &__parsec_dep_ctx,\s*"([^"]*, line (\d+):[^"]*)"\)', open(f, errors="replace").read()):
            if "task" in dl[int(ln)].targets: sites.add(w)
    tot = len(sites); assert set(allr) <= sites, sorted(set(allr) - sites)[:3]
    m("CovTotal", tot); m("CovDeps", len(allr)); m("CovDepsSuite", len(rc_)); m("CovDepsExtraOnly", len([k for k in rx_ if k not in rc_]))
    m("CovPct", f"{100 * len(allr) / tot:.0f}"); m("CovJdfs", len({k.split(",")[0] for k in allr}))
    m("CovRecvs", fmt(sum(n for v in allr.values() for n, b, e in v))); m("CovRecvsSuite", fmt(sum(n for v in rc_.values() for n, b, e in v)))
    m("CovNotOne", sum(1 for v in allr.values() if any(b != e for n, b, e in v)))     # dependencies that received something else than one element
    m("CovNotOneRecvs", fmt(sum(n for v in allr.values() for n, b, e in v if b != e)))
    ex = {}
    for b_, key in (("cpu-cov", "Cov"), ("cuda-before", "Before"), ("cuda-after", "After")):
        txt = read("cov-cpu", f"extra-{b_}.log"); runs = re.findall(r"### (mpiexec[^\n]*)\n(.*?)### rc=(\d+)", txt, re.S)
        ex[key] = [(re.search(r"testing_(\w+)", c).group(1), int(r), [l.strip() for l in o.splitlines() if "||" in l and "=" in l]) for c, o, r in runs]
        m(f"Extra{key}Pass", sum(1 for t, r, l in ex[key] if r == 0)); m(f"Extra{key}Fail", ", ".join(f"\\code{{{tex(t)}}}" for t, r, l in ex[key] if r != 0) or "none")
    m("ExtraRuns", len(ex["Before"])); assert len(ex["Before"]) == len(ex["After"]) == len(ex["Cov"])
    m("ExtraResidLines", sum(len(l) for t, r, l in ex["Before"])); m("ExtraResidSame", 1 if [x[2] for x in ex["Before"]] == [x[2] for x in ex["After"]] else 0)
    assert [(t, r) for t, r, l in ex["Before"]] == [(t, r) for t, r, l in ex["After"]], "an extra run ends differently on the two builds"
gs = read("cov-gpu", "summary.txt")
m("HaveCovGpu", 1 if "# end" in gs else 0)
if "# end" in gs:
    g1 = recv("cov-gpu", "recv-gpu-shm.txt"); g2 = recv("cov-gpu", "recv-ctest.txt")
    m("CovGpuShmRecvs", sum(n for v in g1.values() for n, b, e in v)); m("CovGpuDeps", len(g2)); m("CovGpuRecvs", fmt(sum(n for v in g2.values() for n, b, e in v)))
    m("CovGpuNotOne", sum(1 for v in list(g1.values()) + list(g2.values()) if any(b != e for n, b, e in v)))
    g = re.findall(r"ctest gpu(?:, one process)? rc=\d+ \| (\d+)% tests passed, (\d+) tests failed out of (\d+)", gs)
    m("CovGpuSuite", " and ".join(f"{int(t) - int(f)} of {t}" for _, f, t in g))
# the generated code, before against after (tools/gencmp.py)
for tag, key in (("sd", "Gen"), ("sdcz", "GenAll")):
    txt = read(f"gencmp-{tag}.txt"); m(f"Have{key}", 1 if "unexplained functions:" in txt else 0)
    if "unexplained functions:" not in txt: continue
    gv = dict((k.strip(), v.strip()) for k, v in re.findall(r"^  ([^:\n]+(?:: [^:\n]+)?): (\d+)$", txt, re.M))
    def gget(prefix): return sum(int(v) for k, v in gv.items() if k.startswith(prefix))
    m(f"{key}Files", re.search(r"^files (\d+)", txt, re.M).group(1)); m(f"{key}Unexplained", re.search(r"unexplained functions: (\d+)", txt).group(1))
    m(f"{key}Equal", fmt(int(gv["functions equal"]))); m(f"{key}EqualRecv", fmt(int(gv["functions equal but for the receive"])))
    m(f"{key}Recv", fmt(int(gv["receive"]))); m(f"{key}Pred", fmt(int(gv["predecessors: functions that differ"])))
    m(f"{key}Order", int(gv["order: functions with the same lines in another order"]) + int(gv["order: functions with the same lines in another order, once dependencies are renumbered"]))
    m(f"{key}Arenas", gv["arenas: taskpools whose named arena datatypes are numbered in another order"]); m(f"{key}New", gv["new: allocations of a NEW input"])
    m(f"{key}LookupIn", fmt(int(gv["lookup: entries of inputs that no task sends"]))); m(f"{key}LookupOut", fmt(int(gv["lookup: entries of outputs, which no caller asks for (after)"])))
    m(f"{key}NotRead", fmt(gget("set, not read"))); m(f"{key}Locals", fmt(int(gv["locals read from the copy of the function"]))); m(f"{key}Auto", fmt(int(gv["auto-check"])))
    m(f"{key}Total", fmt(int(gv["functions equal"]) + int(gv["functions equal but for the receive"]) + int(gv["predecessors: functions that differ"]) + int(macros[f"{key}Order"]) + int(gv["arenas: taskpools whose named arena datatypes are numbered in another order"])))

# ---------------------------------------------------------------- suites
def suite(tag, logname, v):
    """(dplasma passed, dplasma total, parsec passed, parsec total, seconds, names of failed tests)"""
    txt = read(tag, logname.format(v=v))
    if not txt or "tests failed out of" not in txt: return None   # not run, or still running
    dp = dt = pp = pt = 0; failed = []
    for name, res in re.findall(r"Test\s+#\d+: (\S+) \.+\s*(Passed|\*\*\*\w+)", txt):
        ok = res in ("Passed", "***Skipped"); isd = name.startswith("dplasma_")
        if isd: dt += 1; dp += ok
        else: pt += 1; pp += ok
        if not ok: failed.append(name)
    sec = re.search(r"Total Test time \(real\) =\s*([\d.]+)", txt)
    tot = re.search(r"tests failed out of (\d+)", txt)
    assert tot and int(tot.group(1)) == dt + pt, (tag, v, tot, dt, pt)
    return dp, dt, pp, pt, float(sec.group(1)), failed

SUITES = [  # key, tag, log, description
    ("Cpu", "cpu", "ctest-cpu-{v}.log", "methane, 32 cores, Release: every test without the \\code{gpu} label"),
    ("Dbg", "dbg", "ctest-cpu-{v}.log", "serotonin, 14 cores, Debug (assertions on): DPLASMA tests without the \\code{gpu} label"),
    ("Prec", "prec", "ctest-cpu-{v}.log", "serotonin, 14 cores, Release, precisions \\code{s}, \\code{d}, \\code{c}, \\code{z}: DPLASMA tests without the \\code{gpu} label"),
    ("GpuM", "gpum", "ctest-gpu-{v}.log", "methane, one A100-PCIE-40GB, Release: every test named \\code{cuda} or \\code{gpu}"),
    ("GpuG", "gpu", "ctest-gpu-{v}.log", "guyot, two A100-SXM4-80GB, Release: every test named \\code{cuda} or \\code{gpu}"),
]
rows = []; have_guyot = False
for key, tag, log, desc in SUITES:
    r = {v: suite(tag, log, v) for v in ("before", "after")}
    if not r["before"] or not r["after"]:
        m(f"Have{key}", 0); rows.append(f"{desc} & \\multicolumn{{4}}{{c}}{{not run yet}}\\\\"); continue
    m(f"Have{key}", 1)
    cells = []
    for v in ("before", "after"):
        dp, dt, pp, pt, sec, failed = r[v]
        cells += [f"{dp}/{dt}", f"{pp}/{pt}" if pt else "--"]
        m(f"Suite{key}{v.capitalize()}", f"{dp + pp} of {dt + pt}"); m(f"Suite{key}{v.capitalize()}Dplasma", dt); m(f"Suite{key}{v.capitalize()}Parsec", pt)
        m(f"Suite{key}{v.capitalize()}Failed", ", ".join(tex(x) for x in failed) if failed else "none")
    rows.append(f"{desc} & " + " & ".join(cells) + "\\\\")
open(os.path.join(GEN, "tab_suites.tex"), "w").write("\n".join(rows) + "\n\\bottomrule\n")

# residuals printed by the suites (-v=5), before against after
sys.path.insert(0, HERE); import residuals
RT = [0, 0, 0]
for key, arg in (("Cpu", "cpu/ctest-cpu-{v}.LastTest.log"), ("Dbg", "dbg/ctest-cpu-{v}.LastTest.log"), ("Prec", "prec/ctest-cpu-{v}.LastTest.log"), ("GpuM", "gpum/ctest-gpu-{v}.LastTest.log"), ("GpuG", "gpu/ctest-gpu-{v}.LastTest.log")):
    r = residuals.compare(arg)
    if not r: continue
    n, nl, same, diff, pairs = r
    if key != "Dbg": RT[0] += n; RT[1] += nl; RT[2] += len(diff)
    m(f"Resid{key}Tests", n); m(f"Resid{key}Lines", f"{nl:,}".replace(",", "{,}")); m(f"Resid{key}Same", same); m(f"Resid{key}Diff", ", ".join(tex(t) for t in diff) if diff else "none")

m("ResidTotalTests", RT[0]); m("ResidTotalLines", f"{RT[1]:,}".replace(",", "{,}")); assert RT[2] == 0, "a Release suite prints different residuals: rewrite the summary"

# ---------------------------------------------------------------- timings
allrows = analyze.load(); S = analyze.summarize(allrows)
TAGOF = {(r["platform"], r["config"]): r["tag"] for r in allrows if r["rep"] == "check"}
def aborted(d):   # finishes on neither build: every timed run failed, or (no timed run) the check run aborts in PaRSEC with the message of issue #110
    if d["n_before"] or d["n_after"]: return False
    if d["fail_before"] and d["fail_after"]: return True
    logs = [read(TAGOF[d["platform"], d["config"]], f"{d['config']}-{v}-rcheck.log") for v in ("before", "after")]
    return d["check_before"] == d["check_after"] == "FAIL" and all("parsec_device_pop_workspace" in x for x in logs)
with open(os.path.join(GEN, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(S[0].keys())); w.writeheader(); w.writerows(S)
PLAT = [("methane-cpu", "Cpu", "One node, CPU (methane, 32 cores)"), ("serotonin-cpu", "Ovh", "One node, small tiles (serotonin, 14 cores)"), ("a00+caffeine", "Mn", "Two nodes, 1 GbE (a00 + caffeine, 8 cores each)"),
        ("methane-a100", "GpuM", "One GPU (methane, A100 40 GB)"), ("guyot", "GpuG", "One, two and four GPUs (guyot, A100 80 GB)")]
def nice(cfg):
    """potrf_dtd-4r-N10000-nb320 -> ('dpotrf, DTD', '4 ranks', 'N=10000, nb=320')"""
    if cfg == "potrf_dtd_untied-4r-N10000": cfg += "-nb320"   # its command has -t 320 like the others
    if ("lowmem" in cfg or cfg.endswith("-check")) and "-nb" not in cfg: cfg += "-nb" + ("500" if cfg.startswith("geqrf") else "1000")  # the -t of the command
    p = cfg.split("-"); name = p[0]; kind = "PTG"
    for suf, k in (("_dtd_untied", "DTD untied"), ("_dtd", "DTD")):
        if name.endswith(suf): name = name[:-len(suf)]; kind = k
    par = ""; size = []
    for x in p[1:]:
        if re.fullmatch(r"\d+r", x): par = f"{x[:-1]} ranks"
        elif re.fullmatch(r"\d+g", x): par = f"{x[:-1]} GPU" + ("s" if x[:-1] != "1" else "")
        elif x == "lowmem": kind += ", 10% of GPU memory"
        elif x.startswith("N"): size.append(f"N={x[1:]}")
        elif x.startswith("nb"): size.append(f"nb={x[2:]}")
        elif x == "check": pass
    return f"d{name}", kind, par, ", ".join(size)
PLATNAME = {"serotonin-cpu": "serotonin", "methane-a100": "one A100, methane", "guyot": "guyot", "methane-cpu": "methane", "a00+caffeine": "two nodes"}
lines = []; worst = {}
for plat, key, title in PLAT:
    ds = [d for d in S if d["platform"] == plat and d["n_before"] and d["n_after"]]
    if not ds: continue
    lines.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{title}}}}}\\\\")
    for d in ds:
        k, kind, par, size = nice(d["config"])
        lab = f"\\code{{{tex(k)}}} {tex(kind)}" + (f", {par}" if par else "") + f", ${size.replace('N=', 'N{=}').replace('nb=', 'nb{=}').replace(', ', ',\\ ')}$"
        chk = d["check_before"] + "/" + d["check_after"] if d["check_before"] != "-" else "--"
        lines.append(f"\\quad {lab} & {d['n_before']} & {d['med_before']:.1f} & {d['med_after']:.1f} & {pct(d['change'] * 100)} & {d['range_before'] * 100:.1f} & {d['range_after'] * 100:.1f} & {chk} & {d['fail_before'] + d['fail_after']}\\\\")
    for d in S:   # configurations that were only checked (-x), at a size where the check finishes
        if d["platform"] == plat and not (d["n_before"] or d["n_after"]) and d["check_before"] != "-":
            k, kind, par, size = nice(d["config"])
            lab = f"\\code{{{tex(k)}}} {tex(kind)}" + (f", {par}" if par else "") + f", ${size.replace('N=', 'N{=}').replace('nb=', 'nb{=}').replace(', ', ',\\ ')}$"
            if aborted(d):
                lines.append(f"\\quad {lab} & \\multicolumn{{8}}{{c@{{}}}}{{aborts on both builds, issue \\#110}}\\\\")
            else:
                lines.append(f"\\quad {lab} & \\multicolumn{{6}}{{c}}{{check only}} & {d['check_before']}/{d['check_after']} & 0\\\\")
    ch = [d["change"] * 100 for d in ds]
    m(f"Perf{key}N", len(ds)); m(f"Perf{key}Min", pct(min(ch))); m(f"Perf{key}Max", pct(max(ch)))
    m(f"Perf{key}Outside", sum(1 for d in ds if d["verdict"] != "within range"))
    m(f"Perf{key}Checks", sum(1 for d in ds for v in ("before", "after") if d[f"check_{v}"] == "pass"))
    m(f"Perf{key}CheckFails", sum(1 for d in ds for v in ("before", "after") if d[f"check_{v}"] == "FAIL"))
    m(f"Perf{key}RunFails", sum(d["fail_before"] + d["fail_after"] for d in ds))
open(os.path.join(GEN, "tab_perf.tex"), "w").write("\n".join(lines) + "\n\\bottomrule\n")
done = [d for d in S if d["n_before"] and d["n_after"]]
m("PerfConfigs", len(done)); m("PerfOutside", sum(1 for d in done if d["verdict"] != "within range"))
m("PerfRuns", sum(d["n_before"] + d["n_after"] for d in done))
m("PerfAllMin", pct(min(d['change'] for d in done) * 100)); m("PerfAllMax", pct(max(d['change'] for d in done) * 100))
chk = [(d["check_before"], d["check_after"]) for d in S if not aborted(d)]
m("CheckRuns", sum(1 for a, b in chk for x in (a, b) if x != "-")); m("CheckFails", sum(1 for a, b in chk for x in (a, b) if x == "FAIL"))
busy = [r for r in allrows if r["rep"] != "check" and r["rc"] == "0" and r["gflops"] and float(r["busy_before"] or 0) > 0.05]   # timed runs only
m("DisturbedRuns", len(busy))
m("CheckPass", int(macros["CheckRuns"]) - int(macros["CheckFails"]))
m("CheckFullSize", sum(1 for d in done for v in ("before", "after") if d[f"check_{v}"] != "-"))   # -x at the timed size
m("CheckReduced", int(macros["CheckRuns"]) - int(macros["CheckFullSize"]))                          # -x at a smaller size (check-only rows)
out = int(macros["PerfOutside"])
m("PerfInsideText", "every difference is inside the range of the runs of one build" if out == 0 else f"{out} differences are outside the range of the runs of one build")
m("PerfOutsideList", ", ".join(f"\\code{{{tex(nice(d['config'])[0])}}} with ${nice(d['config'])[3].replace('N=', 'N{=}').replace('nb=', 'nb{=}')}$ ({pct(d['change'] * 100)}\\,\\%)" for d in done if d["verdict"] != "within range") or "none")
m("PerfInsideSentence", "In every configuration the difference is smaller than the range of the runs of one of the two builds." if out == 0 else ("In one configuration" if out == 1 else f"In {out} configurations") + " the difference is larger than the range of the runs of either build: " + macros["PerfOutsideList"] + ".")
m("PerfSmallTile", next((pct(d['change'] * 100) for d in done if d["config"] == "potrf-N20000-nb120"), "n/a"))
mn = [d for d in done if d["platform"] == "a00+caffeine"]
if mn:
    m("MnTimeMin", f"{min(d['time_before'] for d in mn):.0f}"); m("MnTimeMax", f"{max(d['time_before'] for d in mn):.0f}")
    m("MnMaxRange", f"{max(max(d['range_before'], d['range_after']) for d in mn) * 100:.0f}")
ab = [d for d in S if aborted(d)]
m("AbortConfigs", len(ab)); m("AbortList", "; ".join(f"\\code{{{tex(d['config'])}}} ({PLATNAME.get(d['platform'], d['platform'])})" for d in ab) if ab else "none")
for key, tag in (("CpuJob", "cpu"), ("PrecJob", "prec"), ("DbgJob", "dbg"), ("MnJob", "mn"), ("CovJob", "cov-cpu"), ("CovGpuJob", "cov-gpu"), ("OvhJob", "ovh"), ("GuyotJob", "gpu"), ("GpumJob", "gpum")):
    j = re.findall(r"^# job (\d+)", read(tag, "summary.txt"), re.M); m(key, j[-1] if j else "pending")
# device statistics of the low-memory runs (device_show_statistics): data moved to the device and evictions, all GPU rows summed
def devstats(tag, cfg):
    out = []
    for f in sorted(glob.glob(os.path.join(LOGS, tag, f"{cfg}-*-r[0-9].log"))):
        h = e = 0.0
        for line in open(f, errors="replace"):
            if "| cuda(" in line:   # c[5] is the column "Transferred H2D", c[9] "Evictions"
                c = [x.strip() for x in line.split("|")]
                mm = re.match(r"([\d.]+)\s*(GB|MB|KB|B)", c[5]); h += float(mm.group(1)) * {"GB": 1, "MB": 1e-3, "KB": 1e-6, "B": 1e-9}[mm.group(2)]; e += float(c[9])
        out.append((h, e))
    return out
for key, tag, cfg, full in (("LowM", "gpum", "potrf-1g-lowmem-N40000", "potrf-1g-N40000-nb1000"), ("LowG", "gpu", "potrf-1g-lowmem-N40000", "potrf-1g-N40000-nb1000"), ("LowGTwo", "gpu", "potrf-2g-lowmem-N60000", "potrf-2g-N60000-nb1000")):
    ds_ = devstats(tag, cfg); fs_ = devstats(tag, full)
    if not ds_ or not fs_: continue
    m(f"{key}HMin", f"{min(h for h, e in ds_):.0f}"); m(f"{key}HMax", f"{max(h for h, e in ds_):.0f}")
    m(f"{key}EMin", f"{min(e for h, e in ds_):,.0f}".replace(",", "{,}")); m(f"{key}EMax", f"{max(e for h, e in ds_):,.0f}".replace(",", "{,}"))
    m(f"{key}FullH", f"{max(h for h, e in fs_):.1f}"); m(f"{key}FullE", f"{max(e for h, e in fs_):.0f}")
m("HaveGuyot", "1" if any(d["platform"] == "guyot" for d in done) else "0")

# ---------------------------------------------------------------- the cost of one more shape evaluation per input
# (a) tile-size sweep on serotonin (ovh2.sh): nine runs per build and tile size
import statistics as st_
sw = [r for r in csv.DictReader(open(os.path.join(LOGS, "ovh2.csv")))] if os.path.exists(os.path.join(LOGS, "ovh2.csv")) else []
sw = [r for r in sw if r["gflops"] and r["rc"] == "0" and r["rep"] != "check"]
m("HaveSweep", 1 if sw else 0)
if sw:
    rows_ = []; cf_ = []
    for r in sw:
        if r["config"] not in cf_: cf_.append(r["config"])
    for c in cf_:
        g = {v: [float(r["gflops"]) for r in sw if r["config"] == c and r["version"] == v] for v in ("before", "after")}
        t = {v: [float(r["time_s"]) for r in sw if r["config"] == c and r["version"] == v] for v in ("before", "after")}
        k, N_, nb_ = re.match(r"(\w+)-N(\d+)-nb(\d+)", c).groups(); nt = int(N_) // int(nb_)
        tasks = nt ** 3 if k == "gemm" else nt * nt * (nt + 1) // 2     # GEMM tasks of C = A B; TRSM + GEMM tasks of a triangular solve with nt right-hand-side columns
        ch = (st_.median(g["after"]) / st_.median(g["before"]) - 1) * 100
        below = sum(1 for x in g["after"] for y in g["before"] if x < y); pairs = len(g["after"]) * len(g["before"])
        ns = (st_.median(t["after"]) - st_.median(t["before"])) * 14 / tasks * 1e9
        rng = max((max(g[v]) - min(g[v])) / st_.median(g[v]) for v in g) * 100
        rows_.append(f"\\code{{d{k}}}, $N{{=}}{N_}$ & {nb_} & {fmt(tasks)} & {st_.median(g['before']):.1f} & {st_.median(g['after']):.1f} & {pct(ch)} & {rng:.1f} & {below}/{pairs}\\\\")
        key = f"Sweep{k.capitalize()}{'ABCDEFGHIJ'[cf_.index(c)]}"
        if k == "trsm": i_ = [x for x in cf_ if x.startswith('trsm')].index(c); m(f"SweepTrsmNb{['Zero','One','Two'][i_]}", pct(ch)); m(f"SweepTrsmRange{['Zero','One','Two'][i_]}", f"{rng:.0f}")
        if k == "gemm": m(f"SweepGemmNb{['Zero','One','Two','Three','Four'][[x for x in cf_ if x.startswith('gemm')].index(c)]}", pct(ch)); m(f"SweepGemmNs{['Zero','One','Two','Three','Four'][[x for x in cf_ if x.startswith('gemm')].index(c)]}", f"{ns:.0f}")
    m("SweepReps", len([r for r in sw if r["config"] == cf_[0] and r["version"] == "before"]))
    open(os.path.join(GEN, "tab_sweep.tex"), "w").write("\n".join(rows_) + "\n\\bottomrule\n")
# (b) perf stat and perf record on serotonin (perfstat.sh): user-space instructions of five runs per build, and the share of samples per symbol
PERF = os.path.join(LOGS, "perf"); m("HavePerf", 1 if os.path.exists(os.path.join(PERF, "gemm40-after-r5.stat")) else 0)
if macros["HavePerf"] == "1":
    def pstat(n, v, ev):
        out = []
        for f in sorted(glob.glob(os.path.join(PERF, f"{n}-{v}-r*.stat"))):
            for line in open(f):
                q = line.strip().split(",")
                if len(q) > 3 and q[2] == ev: out.append(float(q[0]))
        return st_.median(out)
    for n, key, tasks in (("gemm40", "Gemm", 120 ** 3), ("trsm48", "Trsm", 150 * 150 * 151 // 2), ("potrf48", "Potrf", None)):
        b_, a_ = pstat(n, "before", "instructions:u"), pstat(n, "after", "instructions:u")
        m(f"Instr{key}", pct((a_ / b_ - 1) * 100, 2))
        if tasks: m(f"Instr{key}PerTask", f"{(a_ - b_) / tasks:.0f}")
    def share(v, sym):
        txt = subprocess.run(["perf", "report", "-i", os.path.join(PERF, f"gemm40-{v}.data"), "--no-children", "-g", "none", "--sort", "symbol", "--stdio"], capture_output=True, text=True).stdout
        g = re.search(rf"^\s*([\d.]+)%\s+\[\.\] {sym}\s", txt, re.M); return float(g.group(1)) if g else 0.0
    cache = os.path.join(PERF, "shares.txt")
    if not os.path.exists(cache):
        open(cache, "w").write("\n".join(f"{v} {sym} {share(v, sym)}" for v in ("before", "after") for sym in ("dplasma_get_datatype_from_info", "data_lookup_of_dgemm_NN_summa_GEMM")) + "\n")
    sh = {(l.split()[0], l.split()[1]): float(l.split()[2]) for l in open(cache)}
    m("ShareDtBefore", f"{sh['before', 'dplasma_get_datatype_from_info']:.2f}"); m("ShareDtAfter", f"{sh['after', 'dplasma_get_datatype_from_info']:.2f}")
    m("ShareLookupBefore", f"{sh['before', 'data_lookup_of_dgemm_NN_summa_GEMM']:.2f}"); m("ShareLookupAfter", f"{sh['after', 'data_lookup_of_dgemm_NN_summa_GEMM']:.2f}")
    j = re.findall(r"^# job (\d*)", read("perf", "summary.txt"), re.M); m("PerfJob", (j[-1] if j and j[-1] else "81178"))
cg = next((d for d in done if d["platform"] == "methane-cpu" and d["config"] == "gemm-N16000-nb320"), None)
m("PerfCpuGemm", pct(cg["change"] * 100) if cg else "n/a")
j = re.findall(r"^# job (\d+)", read("ovh2", "summary.txt"), re.M); m("SweepJob", j[-1] if j else "pending")
# the two-node dgemm again, 40 runs per arm (build-parsec-bump/slow3.sh; arms N and C are the baseline binary, S this change)
rr = os.path.join(LOGS, "rerun", "slow3.csv"); m("HaveRerun", 1 if os.path.exists(rr) else 0)
if os.path.exists(rr):
    q = [r for r in csv.DictReader(open(rr)) if r["gflops"] and r["rc"] == "0"]
    kw = [float(r["gflops"]) for r in q if r["arm"] in "NC"]; sh_ = [float(r["gflops"]) for r in q if r["arm"] == "S"]
    m("RerunKwN", len(kw)); m("RerunShN", len(sh_)); m("RerunKw", f"{st_.median(kw):.1f}"); m("RerunSh", f"{st_.median(sh_):.1f}")
    m("RerunChange", pct((st_.median(sh_) / st_.median(kw) - 1) * 100)); m("RerunSd", f"{st_.stdev(sh_) / st_.mean(sh_) * 100:.1f}")
rc2 = os.path.join(LOGS, "rerun", "slowcpu.csv"); m("HaveRerunCpu", 1 if os.path.exists(rc2) else 0)
if os.path.exists(rc2):   # methane again, 16 runs per arm: N and C are the baseline binary (two sets of runs), S this change
    q = [r for r in csv.DictReader(open(rc2)) if r["gflops"] and r["rc"] == "0"]
    for cf_, key in (("gemm-N16000-nb320", "Gemm"), ("geqrf-N20000-nb320", "Geqrf")):
        G_ = {a_: [float(r["gflops"]) for r in q if r["arm"] == a_ and r["config"] == cf_] for a_ in "NCS"}
        m(f"RerunCpu{key}", pct((st_.mean(G_["S"]) / st_.mean(G_["N"] + G_["C"]) - 1) * 100)); m(f"RerunCpu{key}Self", pct((st_.mean(G_["C"]) / st_.mean(G_["N"]) - 1) * 100))
        m("RerunCpuN", len(G_["S"]))
og = next((d for d in done if d["platform"] == "serotonin-cpu" and d["config"] == "gemm-N4800-nb40"), None)
if og: m("OvhGemmChange", pct(og["change"] * 100)); m("OvhGemmBefore", f"{og['med_before']:.1f}"); m("OvhGemmAfter", f"{og['med_after']:.1f}")
m("HaveOvh", 1 if "PerfOvhN" in macros else 0); m("HaveGpuTimings", 1 if "PerfGpuMN" in macros else 0)
for k in ["CovGpuDeps", "CovGpuShmRecvs", "CovGpuSuite", "CovGpuRecvs", "CovGpuNotOne"] + [f"Perf{p_}{x}" for p_ in ("Ovh", "GpuM", "GpuG", "Mn", "Cpu") for x in ("Min", "Max", "Outside")] \
       + [f"Resid{p_}{x}" for p_ in ("GpuM", "GpuG", "Dbg") for x in ("Lines", "Same", "Tests")] + [f"Suite{p_}{x}" for p_ in ("GpuM", "GpuG") for x in ("Before", "After")] + ["MnTimeMin", "MnTimeMax", "MnMaxRange"]:
    if k not in macros: m(k, "n/a")   # a job that has not finished: the text that uses these is switched off by a Have... flag
with open(os.path.join(GEN, "numbers_auto.tex"), "w") as f:
    for k in sorted(macros): f.write(f"\\newcommand{{\\{k}}}{{{macros[k]}}}\n")

# ---------------------------------------------------------------- figure
def figure():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.font_manager as fm
    sys.path.insert(0, HERE); import figtools as ft
    plt.style.use(os.path.join(HERE, "paper.mplstyle"))
    for fp in glob.glob(os.path.join(HERE, "fonts", "*.otf")): fm.fontManager.addfont(fp)
    plt.rcParams["font.family"] = "TeX Gyre Termes"
    BASE, PR = "#D55E00", "#0072B2"   # the colors of baseline and pull request in every report of this repository
    groups = [(plat, title, [d for d in done if d["platform"] == plat]) for plat, _, title in PLAT]
    groups = [g for g in groups if g[2]]
    LIM = 15.0
    left = [g for g in groups if g[0] in ("methane-cpu", "serotonin-cpu", "a00+caffeine")]; right = [g for g in groups if g not in left]
    cols = [c for c in (left, right) if c]
    nrow = max(sum(len(g[2]) + 1.6 for g in c) for c in cols)
    H = 0.62 + 0.165 * nrow; bot = 0.62 / H; top = 1 - 0.04 / H
    fig = plt.figure(figsize=(6.5, H))
    import matplotlib.transforms as mt
    XPOS = [0.212, 0.768]; W = 0.218; XT = [0.004, 0.448]   # axes, and the left edge of each column's label gutter (figure fractions)
    for ci, col in enumerate(cols):
        ax = fig.add_axes([XPOS[ci], bot, W, top - bot])
        y = 0; yt = []; yl = []
        for plat, title, ds in col:
            ax.text(XT[ci], y - 0.1, title, fontsize=7.5, fontweight="bold", va="center", ha="left", transform=mt.blended_transform_factory(fig.transFigure, ax.transData), zorder=6, bbox=dict(fc="white", ec="none", pad=1.2))
            y += 1
            for d in ds:
                mb = d["med_before"]
                b0, b1 = (d["min_before"] / mb - 1) * 100, (d["max_before"] / mb - 1) * 100
                a0, a1, am = (d["min_after"] / mb - 1) * 100, (d["max_after"] / mb - 1) * 100, d["change"] * 100
                ax.barh(y, min(b1, LIM) - max(b0, -LIM), left=max(b0, -LIM), height=0.62, color=BASE, alpha=0.30, lw=0, zorder=2)
                ax.plot([max(a0, -LIM), min(a1, LIM)], [y, y], color=PR, lw=1.0, zorder=3, solid_capstyle="butt")
                for e in (a0, a1):
                    if abs(e) <= LIM: ax.plot([e, e], [y - 0.22, y + 0.22], color=PR, lw=1.0, zorder=3)
                for e, c, dy in ((a0, PR, 3.0), (a1, PR, 3.0), (b0, BASE, -3.0), (b1, BASE, -3.0)):
                    if abs(e) > LIM:   # a range that leaves the axis: say where it ends
                        side = -1 if e < 0 else 1
                        ax.annotate(f"{e:+.0f}%", (side * LIM, y), xytext=(-2 * side, dy), textcoords="offset points", fontsize=7, color=c,
                                    ha="left" if side < 0 else "right", va="bottom" if dy > 0 else "top")
                        if c == PR: ax.plot(side * LIM, y, marker="<" if side < 0 else ">", color=PR, ms=3.5, zorder=4, clip_on=False)
                ax.plot(am, y, "o", color=PR, ms=3.8, mec="white", mew=0.5, zorder=5)
                k, kind, par, size = nice(d["config"])
                yt.append(y); yl.append(f"{k} {kind}".replace("10% of GPU memory", "10% memory") + (f", {par}" if par else "") + f"  {size.replace('N=', '').replace(', nb=', ' / ')}")
                y += 1
            y += 0.6
        ax.axvline(0, color="0.25", lw=0.6, zorder=1)
        ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7); ax.set_ylim(nrow - 0.9, -0.8); ax.set_xlim(-LIM, LIM)
        ax.set_xticks([-15, -10, -5, 0, 5, 10, 15])
        ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    fig.text(0.5, 0.33 / H, "GFlop/s of each run relative to the baseline median (%)", ha="center", va="center", fontsize=8)
    h = [plt.Rectangle((0, 0), 1, 1, color=BASE, alpha=0.30, lw=0), plt.Line2D([0], [0], color=PR, marker="o", mec="white", mew=0.5, ms=3.8, lw=1.0)]
    fig.legend(h, ["baseline (keywords, f08893e3): min to max of its runs", "this change (shapes): median, min to max"], loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    ft.save(fig, os.path.join(FIGS, "fig_change"))
figure()
print("macros:", len(macros), "| configs:", len(done), "| guyot:", macros["HaveGuyot"])
