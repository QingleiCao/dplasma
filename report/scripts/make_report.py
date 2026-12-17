#!/usr/bin/env python3
"""Turn the logs of build-combo/logs into the numbers, tables and figure of the report.

Inputs (all under ../../logs relative to this script):
  methane-summary.txt, methane-{before,after}-ctest.log      A100 (methane), run directly
  onecore2-summary.txt                                        getrf one-core runs (rerun with per-test logs)
  leconte-summary.txt, leconte-{before,after}-*.log           V100s (leconte), Slurm
  build-*.rev                                                 provenance of each build
Outputs: ../gen/*.tex, ../figs/fig_v100_potrf.pdf
"""
import os, re, sys, glob, statistics as st, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.normpath(os.path.join(HERE, "..", "..", "logs"))
GEN = os.path.normpath(os.path.join(HERE, "..", "gen"))
FIGS = os.path.normpath(os.path.join(HERE, "..", "figs"))
SRC = "/home/qcao3/dplasma/build-combo/src-after"
os.makedirs(GEN, exist_ok=True)

def read(name):
    with open(os.path.join(LOGS, name), errors="replace") as f:
        t = f.read()
    # run() in the job scripts greps the first "gflops" match per run, and testers print two
    # (factorization and factorization+solve), so a summary line wraps once: join it back.
    return re.sub(r"\n(?=[0-9.]+ gflops \|)", " ", t)

def tex(s):
    return s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("#", "\\#").replace("&", "\\&")

macros = {}
def m(name, value):
    # TeX control words are letters only
    for a, b in (("3200", "Small"), ("9600", "Large"), ("A100", "A"), ("V100", "V"), ("2gpu", "Two")):
        name = name.replace(a, b)
    assert name.isalpha(), name
    macros[name] = value

# ---------------------------------------------------------------- provenance
def git(*a):
    return subprocess.check_output(["git", "-C", SRC] + list(a), text=True).strip()
base = "0fcf0f73"
commits = git("log", "--reverse", "--format=%h|%s", f"{base}..HEAD").splitlines()
m("EvalSha", git("rev-parse", "--short=8", "HEAD"))
m("BaseSha", base)
m("ParsecSha", "98debcdef")
stat = git("diff", "--shortstat", f"{base}..HEAD")
mm = re.search(r"(\d+) files? changed, (\d+) insertions?\(\+\), (\d+) deletions?", stat)
m("DiffStat", f"{mm.group(1)} files, +{mm.group(2)}/$-${mm.group(3)} lines")
origin = {}  # subject -> (fork PR, original sha)
fork = {"e0d5af53": 1, "ed5d05c1": 3, "ead27e7d": 5, "bcfe219d": 5, "935acc29": 5, "68cd5f3c": 11, "f409652f": 11}
rows = []
for line in commits:
    sha, subj = line.split("|", 1)
    body = git("log", "-1", "--format=%B", sha)
    cp = re.search(r"cherry picked from commit ([0-9a-f]{8})", body)
    o = cp.group(1) if cp else "?"
    files = git("show", "--format=", "--shortstat", sha).strip()
    fm = re.search(r"(\d+) insertions?\(\+\)", files); dm = re.search(r"(\d+) deletions?", files)
    rows.append((sha[:8], subj, fork.get(o, "?"), o, f"+{fm.group(1) if fm else 0}/$-${dm.group(1) if dm else 0}"))
keys = ["ShaHooks", "ShaPotrf", "ShaGeqrfPush", "ShaGeqrfTest", "ShaGeqrfSize", "ShaJoin", "ShaJoinTest"]
for k, r in zip(keys, rows):
    m(k, r[0])
with open(os.path.join(GEN, "tab_commits.tex"), "w") as f:
    f.write("\\begin{table}[t]\\centering\\small\n\\caption{The commits of this pull request, in order, all on \\code{%s}. Each is a signed \\code{git cherry-pick -x} of the fork commit it names; the fork pull requests are closed in favour of this one.}\\label{tab:commits}\n" % base)
    f.write("\\begin{tabularx}{\\linewidth}{@{}lXlll@{}}\\toprule\nCommit & Subject & Fork PR & From & Lines\\\\\\midrule\n")
    for sha, subj, pr, o, lines in rows:
        f.write(f"\\code{{{sha}}} & {tex(subj)} & \\#{pr} & \\code{{{o}}} & {lines}\\\\\n")
    f.write("\\bottomrule\\end{tabularx}\n\\end{table}\n")

# ---------------------------------------------------------------- methane
ms = read("methane-summary.txt")
m("MethaneLoad", re.search(r"load ([0-9.]+)", ms).group(1))
def cells(prefix, text):
    return [l for l in text.splitlines() if l.startswith(prefix)]
def rc(l):
    return int(re.search(r" rc=(\d+)", l).group(1))
nh = {}
for v in ("before", "after"):
    for h in ("set", "null"):
        ls = cells(f"nullhooks-{v}-{h}-", ms)
        ok = sum(1 for l in ls if rc(l) == 0 and "2 correct-lines, 0 bad-lines" in l)
        seg = sum(1 for l in ls if rc(l) == 139)
        nh[(v, h)] = (ok, seg, len(ls))
m("NhBeforeNullSeg", f"{nh[('before','null')][1]} of {nh[('before','null')][2]}")
m("NhAfterNullOk", f"{nh[('after','null')][0]} of {nh[('after','null')][2]}")
m("NhSetOk", f"{nh[('before','set')][0]+nh[('after','set')][0]} of {nh[('before','set')][2]+nh[('after','set')][2]}")
m("NullhooksSummary", f"With a test-only tester whose matrix has NULL hooks, \\code{{testing\\_dpotrf}} on the A100 segfaults in {nh[('before','null')][1]} of {nh[('before','null')][2]} runs on master and is correct in {nh[('after','null')][0]} of {nh[('after','null')][2]} with the fix.")
gq = {}
for v in ("before", "after"):
    ls = cells(f"geqrf-a100-{v}-shape", ms)
    gq[v] = ls
gb_abort = sum(1 for l in gq["before"] if rc(l) == 250 and "workspac" in l)
ga_ok = sum(1 for l in gq["after"] if rc(l) == 0 and "3 correct-lines, 0 bad-lines" in l)
m("GqAAbort", f"{gb_abort} of {len(gq['before'])}"); m("GqAOk", f"{ga_ok} of {len(gq['after'])}")

def ctest_result(name):
    # Per-test lines, so that a ctest killed before its summary (master on the V100) still counts.
    # A master log that was too large to keep has a .filtered.log next to it (repeated warnings counted, not kept).
    fn = name[:-4] + ".filtered.log" if os.path.exists(os.path.join(LOGS, name[:-4] + ".filtered.log")) else name
    t = read(fn)
    tests = re.findall(r"^\s*\d+/(\d+) Test\s+#\d+: (\S+) \.*\s*(?:\*\*\*)?(Passed|Timeout|Failed|Exception: \w+|Not Run)\s+([0-9.]+) sec", t, re.M)
    if not tests:
        raise ValueError("no test lines")
    total = int(tests[0][0])
    tt = re.search(r"Total Test time \(real\) =\s*([0-9.]+) sec", t)
    res = dict(total=total, run=len(tests), passed=sum(1 for x in tests if x[2] == "Passed"),
               timeout=sum(1 for x in tests if x[2] == "Timeout"),
               failed=sum(1 for x in tests if x[2] not in ("Passed", "Timeout")),
               names=[(x[1], x[2]) for x in tests if x[2] != "Passed"],
               summary=tt is not None, time=float(tt.group(1)) if tt else None, log=fn)
    res["notrun"] = total - len(tests)
    return res
ct = {}
for v in ("before", "after"):
    try:
        ct[("a100", v)] = ctest_result(f"methane-{v}-ctest.log")
    except Exception as e:
        print("no methane ctest", v, e)

# ---------------------------------------------------------------- one-core getrf (rerun)
oc = {}
if os.path.exists(os.path.join(LOGS, "onecore2-summary.txt")):
    for l in read("onecore2-summary.txt").splitlines():
        mm = re.match(r"onecore (\w+) (testing_\w+): correct (\d+) / suspicious (\d+) / other (\d+) of (\d+)", l)
        if mm:
            oc[(mm.group(1), mm.group(2))] = tuple(int(x) for x in mm.group(3, 4, 5, 6))

# ---------------------------------------------------------------- leconte
ls_ = read("leconte-summary.txt") if os.path.exists(os.path.join(LOGS, "leconte-summary.txt")) else ""
bufs = re.findall(r"^(.*?) n=(\d+) (lower|upper): S=(\d+) D=(\d+) C=(\d+) Z=(\d+)", ls_ + "\n" + read("bufsize-methane.txt"), re.M)
with open(os.path.join(GEN, "tab_bufsize.tex"), "w") as f:
    f.write("\\begin{table}[t]\\centering\\small\n\\caption{Workspace size (elements) that \\code{cusolverDn?potrf\\_bufferSize} returns for one $320\\times320$ tile, CUDA 12.6 (\\code{tools/bufsize.cu}). Master gave every precision the \\textbf{D} column; with this pull request each precision gets its own. The \\code{c} precision is not built in the tests of this report, but gets the same fix.}\\label{tab:bufsize}\n")
    f.write("\\begin{tabular}{@{}llrrrr@{}}\\toprule\nGPU & \\code{uplo} & S & D & C & Z\\\\\\midrule\n")
    seen = set()
    for gpu, n, uplo, s, d, c, z in bufs:
        key = (gpu.strip(), uplo)
        if key in seen: continue
        seen.add(key)
        f.write(f"{tex(gpu.replace('NVIDIA ','').strip())} & {uplo} & {s} & {d} & {c} & {z}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n\\end{table}\n")
for gpu, n, uplo, s, d, c, z in bufs:
    if "V100" in gpu and uplo == "lower":
        m("BufVS", s); m("BufVD", d)

def lines(prefix):
    return [l for l in ls_.splitlines() if l.startswith(prefix)]
def field(l, k):
    mm = re.search(k + r"=(\d+)", l); return int(mm.group(1)) if mm else None
def gflops(l):
    mm = re.search(r"\| ([0-9.]+) gflops", l); return float(mm.group(1)) if mm else None
direct = {}
for v in ("before", "after"):
    for p in ("spotrf", "spoinv", "dpotrf", "dpoinv", "dgeqrf"):
        l = lines(f"{v}-v100-{p} ")
        if l:
            direct[(v, p)] = l[0]
    for i in (1, 2, 3):
        l = lines(f"{v}-2gpu-dgeqrf-shape{i} ")
        if l:
            direct[(v, f"2gpu-dgeqrf-{i}")] = l[0]
    for kind, pat in (("v100", f"{v}-v100-1gpu.log"), ("2gpu", f"{v}-2gpu.log")):
        fn = f"leconte-{pat}"
        if os.path.exists(os.path.join(LOGS, fn)) or os.path.exists(os.path.join(LOGS, fn[:-4] + ".filtered.log")):
            try:
                ct[(kind, v)] = ctest_result(fn)
            except Exception as e:
                print("no", fn, e)

# device statistics: kernels per device, from PaRSEC's table (--mca device_show_statistics 1)
def devstats(logname):
    p = os.path.join(LOGS, logname)
    if not os.path.exists(p) or os.path.getsize(p) > 50e6: return None
    t = open(p, errors="replace").read()
    rows = re.findall(r"\|\s+Dev\s+\d+\s+\|\s+(\d+)\s+\|[^\n]*\|\s+(cpu-cores|cuda\(\d+\))\s*$", t, re.M)
    if not rows: return None
    d = {}
    for k, dev in rows: d[dev] = d.get(dev, 0) + int(k)
    return d

def leconte_cell(v, key):
    l = direct.get((v, key))
    if not l: return None
    return dict(rc=rc(l), secs=float(re.search(r" rc=\d+ ([0-9.]+)s", l).group(1)), declines=field(l, "declines"),
                gflops=gflops(l), ok=l.count("CORRECT"), line=l)

def fmt_int(n):
    return f"{n:,}".replace(",", "\\,")

# direct V100 runs -> macros and the device table
dv = {}
for v in ("before", "after"):
    for p in ("spotrf", "spoinv", "dpotrf", "dpoinv", "dgeqrf"):
        dv[(v, p)] = leconte_cell(v, p)
    for i in (1, 2, 3):
        dv[(v, f"g2-{i}")] = leconte_cell(v, f"2gpu-dgeqrf-{i}")
if dv.get(("before", "spotrf")):
    m("VSpotrfBeforeDecl", fmt_int(dv[("before", "spotrf")]["declines"]))
    m("VSpoinvBeforeDecl", fmt_int(dv[("before", "spoinv")]["declines"]))
    m("VSpotrfBeforeSecs", f"{dv[('before','spotrf')]['secs']:.0f}")
    m("VSpotrfAfterSecs", f"{dv[('after','spotrf')]['secs']:.1f}")
    m("VSpoinvAfterSecs", f"{dv[('after','spoinv')]['secs']:.1f}")
    m("VDeclRate", f"{dv[('before','spotrf')]['declines']/dv[('before','spotrf')]['secs']:,.0f}".replace(",", "\\,"))
    gb = [dv[("before", f"g2-{i}")] for i in (1, 2, 3)]; ga = [dv[("after", f"g2-{i}")] for i in (1, 2, 3)]
    m("VGqTwoAbort", f"{sum(1 for c in gb if c and c['rc'] == 250)} of 3")
    m("VGqTwoOk", f"{sum(1 for c in ga if c and c['rc'] == 0 and c['ok'] >= 3)} of 3")
    m("VGqTwoPerf", ", ".join(f"{c['gflops']:.0f}" for c in ga))
    m("VGqOnePerf", f"{dv[('after','dgeqrf')]['gflops']:.0f}")

# kernels per device for every direct run that printed statistics
dev_rows = []
names = [("spotrf", "\\code{spotrf} $N{=}3200$", "v100-spotrf"), ("spoinv", "\\code{spoinv} $N{=}3200$", "v100-spoinv"),
         ("dpotrf", "\\code{dpotrf} $N{=}3200$", "v100-dpotrf"), ("dpoinv", "\\code{dpoinv} $N{=}3200$", "v100-dpoinv"),
         ("dgeqrf", "\\code{dgeqrf} shape 1, 1 GPU", "v100-dgeqrf")] + \
        [(f"g2-{i}", f"\\code{{dgeqrf}} shape {i}, 2 GPUs", f"2gpu-dgeqrf-shape{i}") for i in (1, 2, 3)]
for key, label, logk in names:
    for v in ("before", "after"):
        c = dv.get((v, key))
        if not c: continue
        ds = devstats(f"leconte-{v}-{logk}.log")
        if ds:
            cuda = " / ".join(fmt_int(ds[k]) for k in sorted(ds) if k.startswith("cuda"))
            res = f"{fmt_int(ds.get('cpu-cores', 0))} & {cuda}"
        else:
            res = "\\multicolumn{2}{c}{no statistics}"
        out = "correct" if c["rc"] == 0 and c["ok"] else ("killed at 600\\,s" if c["rc"] == 124 else ("abort (rc %d)" % c["rc"]))
        dev_rows.append(f"{label} & {'master' if v == 'before' else 'this PR'} & {out} & {fmt_int(c['declines'])} & {res}\\\\")
    dev_rows.append("\\addlinespace[2pt]")
with open(os.path.join(GEN, "tab_dev.tex"), "w") as f:
    f.write("\\begin{table}[t]\\centering\\small\n\\caption{Direct runs on leconte's V100s (Slurm job %s), \\code{-t 320 -x}: outcome, number of GPU declines (``falling back to another incarnation'' warnings), and kernels executed per device in the whole run (matrix generation and the checks of \\code{-x} included), from PaRSEC's device statistics. Shapes as in Table~\\ref{tab:tests}. On master, the single-precision runs were killed by the 600\\,s timeout before PaRSEC printed its statistics; the QR runs abort before it.}\\label{tab:dev}\n" % "79888")
    f.write("\\begin{tabular}{@{}llrrrr@{}}\\toprule\nRun & Build & Outcome & Declines & CPU kernels & GPU kernels\\\\\\midrule\n")
    f.write("\n".join(dev_rows[:-1]) + "\n\\bottomrule\\end{tabular}\n\\end{table}\n")
m("LeconteJob", "79888")

# ---------------------------------------------------------------- test matrix
def oc_sum(v, col):
    return sum(x[col] for (vv, t), x in oc.items() if vv == v), sum(x[3] for (vv, t), x in oc.items() if vv == v)
def ctcell(c):
    if not c: return "--"
    s_ = f"{c['passed']}/{c['total']} passed"
    bad = []
    if c["timeout"]: bad.append(f"{c['timeout']} timed out")
    if c["failed"]: bad.append(f"{c['failed']} failed")
    if c["notrun"]: bad.append(f"{c['notrun']} not run")
    return s_ + (" (" + ", ".join(bad) + ")" if bad else "")
rows_t = []
rows_t.append(("NULL hooks, \\code{dpotrf} $N{=}3200$, test-only tester", "A100",
               f"segfault {nh[('before','null')][1]}/{nh[('before','null')][2]}", f"correct {nh[('after','null')][0]}/{nh[('after','null')][2]}"))
rows_t.append(("\\quad control: hooks set", "A100", f"correct {nh[('before','set')][0]}/{nh[('before','set')][2]}", f"correct {nh[('after','set')][0]}/{nh[('after','set')][2]}"))
if dv.get(("before", "spotrf")):
    for p in ("spotrf", "spoinv"):
        b_, a_ = dv[("before", p)], dv[("after", p)]
        rows_t.append((f"\\code{{{p}}} $N{{=}}3200$, 1 GPU", "V100",
                       f"killed at {b_['secs']:.0f}\\,s; {fmt_int(b_['declines'])} declines" if b_["rc"] == 124 else f"rc {b_['rc']}",
                       f"correct in {a_['secs']:.1f}\\,s; {a_['declines']} declines" if a_["rc"] == 0 else f"rc {a_['rc']}"))
    for p in ("dpotrf", "dpoinv"):
        b_, a_ = dv[("before", p)], dv[("after", p)]
        rows_t.append((f"\\quad control: \\code{{{p}}}", "V100", "correct" if b_["rc"] == 0 else f"rc {b_['rc']}", "correct" if a_["rc"] == 0 else f"rc {a_['rc']}"))
rows_t.append(("\\code{dgeqrf}, 3 shapes, 1 GPU", "A100", f"abort {gb_abort}/{len(gq['before'])}", f"correct {ga_ok}/{len(gq['after'])}"))
if dv.get(("before", "dgeqrf")):
    rows_t.append(("\\code{dgeqrf}, shape 1, 1 GPU", "V100", "abort" if dv[("before", "dgeqrf")]["rc"] == 250 else "?", "correct" if dv[("after", "dgeqrf")]["rc"] == 0 else "?"))
    rows_t.append(("\\code{dgeqrf}, 3 shapes, 2 GPUs", "2$\\times$V100", f"abort {macros['VGqTwoAbort'].replace(' of ', '/')}", f"correct {macros['VGqTwoOk'].replace(' of ', '/')}"))
if oc:
    ob = oc_sum("before", 1); oa = oc_sum("after", 0)
    rows_t.append(("\\code{\\{s,d\\}getrf\\_\\{1d,qrf\\}}, 4 threads on one core", "CPU only", f"suspicious {ob[0]}/{ob[1]}", f"correct {oa[0]}/{oa[1]}"))
    m("OcBefore", f"{ob[0]} of {ob[1]}"); m("OcAfter", f"{oa[0]} of {oa[1]}")
rows_t.append(("\\code{ctest -L dplasma} (all)", "A100", ctcell(ct.get(("a100", "before"))), ctcell(ct.get(("a100", "after")))))
rows_t.append(("\\code{ctest -L dplasma -R 1gpu}", "V100", ctcell(ct.get(("v100", "before"))), ctcell(ct.get(("v100", "after")))))
rows_t.append(("\\code{ctest -L dplasma -R '2gpu|lowmem'}", "2$\\times$V100", ctcell(ct.get(("2gpu", "before"))), ctcell(ct.get(("2gpu", "after")))))
with open(os.path.join(GEN, "tab_tests.tex"), "w") as f:
    f.write("\\begin{table*}[t]\\centering\\small\n\\caption{Every check, on master (\\code{%s}) and on this pull request (\\code{%s}), PaRSEC \\code{98debcdef} in both. A100: \\emph{methane}, run directly; V100: \\emph{leconte}, Slurm job 79888. QR shapes: 1 = \\code{-M 1940 -N 1300 -K 97 -t 320} (the shape of fork PR \\#5), 2 = \\code{-N 4096 -t 256 -i 32}, 3 = \\code{-M 8192 -N 4096 -t 256 -i 32}. ``Declines'': GPU tasks that PaRSEC handed back (``falling back to another incarnation''). The suites of this pull request contain the eight new tests; master's do not have them.}\\label{tab:tests}\n" % (base, macros["EvalSha"]))
    f.write("\\begin{tabularx}{\\linewidth}{@{}>{\\raggedright\\arraybackslash}Xl>{\\raggedright\\arraybackslash}p{4.4cm}>{\\raggedright\\arraybackslash}p{3.3cm}@{}}\\toprule\nCheck & GPU & master & this PR\\\\\\midrule\n")
    for r in rows_t:
        f.write(" & ".join(r) + "\\\\\n")
    f.write("\\bottomrule\\end{tabularx}\n\\end{table*}\n")
for k, c in ct.items():
    m("Ct" + k[0].capitalize().replace("2gpu", "Two") + k[1].capitalize(), ctcell(c))
if ("v100", "before") in ct:
    m("CtVBeforeKilled", "3600")

# ---------------------------------------------------------------- perf (V100)
perf = {}
for l in ls_.splitlines():
    mm = re.match(r"perf-(before|after)-(\w+)-N(\d+)-r(\d+) rc=(\d+)", l)
    if mm:
        g = gflops(l)
        perf.setdefault((mm.group(1), mm.group(2), int(mm.group(3))), []).append((g, int(mm.group(5)), field(l, "declines")))
if perf:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, HERE); import figtools as ft
    plt.style.use(os.path.join(HERE, "paper.mplstyle"))
    import matplotlib.font_manager as fm
    for fp in glob.glob(os.path.join(HERE, "fonts", "*.otf")): fm.fontManager.addfont(fp)
    plt.rcParams["font.family"] = "TeX Gyre Termes"
    cases = [("spotrf", 3200), ("spotrf", 9600), ("dpotrf", 3200), ("dpotrf", 9600)]
    fig, ax = plt.subplots(figsize=(6.5, 2.5))
    ymax = max(g for vs in perf.values() for g, r, d in vs if g)
    for i, (p, N) in enumerate(cases):
        for j, (v, col, mk) in enumerate((("before", "#D55E00", "o"), ("after", "#0072B2", "s"))):
            runs = perf.get((v, p, N), [])
            vals = [g for g, r, d in runs if g is not None and r == 0]
            x = i + (j - 0.5) * 0.36
            ax.scatter([x] * len(vals), vals, s=16, color=col, marker=mk, zorder=3,
                       label=("master" if v == "before" else "this PR") if i == 2 else None, linewidths=0.6, edgecolors="black")
            if vals:
                md = st.median(vals); ax.hlines(md, x - 0.14, x + 0.14, color="black", lw=1.0, zorder=4)
                m(f"Perf{v.capitalize()}{p.capitalize()}{N}", f"{md:.0f}")
            elif runs:
                ax.scatter([x], [0], marker="x", s=22, color=col, zorder=5, clip_on=False, linewidths=1.2)
                ax.annotate(f"no result:\nboth runs\nkilled at 600 s", (x, 0), xytext=(0, 9), textcoords="offset points",
                            ha="center", va="bottom", fontsize=6.5, color=col)
        b = [g for g, r, d in perf.get(("before", p, N), []) if g and r == 0]; a = [g for g, r, d in perf.get(("after", p, N), []) if g and r == 0]
        if a and b:
            ratio = st.median(a) / st.median(b)
            m(f"PerfRatio{p.capitalize()}{N}", f"{ratio:.2f}")
            ax.annotate(f"{ratio:.2f}$\\times$", (i, max(a + b)), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(cases))); ax.set_xticklabels([f"{p}, N={N}" for p, N in cases])
    ax.set_ylabel("GFlop/s (one V100)"); ax.set_ylim(0, ymax * 1.15)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_v100_potrf.pdf")); fig.savefig(os.path.join(FIGS, "fig_v100_potrf.png"), dpi=150)
    m("PerfFailedRuns", str(sum(1 for k, vs in perf.items() for g, r, d in vs if r != 0)))
    m("PerfReps", str(min(len(vs) for vs in perf.values())))

# ---------------------------------------------------------------- A100 extras: QR speed, compute-sanitizer
ga_perf = [gflops(l.replace(" | ", " | ", 1)) or float(re.search(r"([0-9.]+) gflops", l).group(1)) for l in gq["after"]]
m("GqAPerf", ", ".join(f"{g:.0f}" for g in ga_perf))
san = {}
if os.path.exists(os.path.join(LOGS, "sanitize-summary.txt")):
    stx = read("sanitize-summary.txt")
    m("SanVersion", re.search(r"Version ([0-9.]+)", stx).group(1))
    for l in stx.splitlines():
        mm = re.match(r"sanitize-(before|after)-(\w+) rc=(\d+) .*invalid-accesses (\d+) \| (\d+) fact-correct \| declines (\d+)", l)
        if mm:
            san[(mm.group(1), mm.group(2))] = dict(rc=int(mm.group(3)), oob=int(mm.group(4)), ok=int(mm.group(5)), decl=int(mm.group(6)),
                                                   gpu=(devstats(f"sanitize-{mm.group(1)}-{mm.group(2)}.log") or {}).get("cuda(0)"))
    m("SanRuns", str(len(san)))
    m("SanOob", str(sum(v["oob"] for v in san.values())))
    m("SanOk", str(sum(1 for v in san.values() if v["rc"] == 0 and v["ok"] == 1)))
    m("SanGpuKernels", str(san[("before", "spotrf")]["gpu"]))

# ---------------------------------------------------------------- write
import json
with open(os.path.join(GEN, "data.json"), "w") as f:
    json.dump(dict(nh={f"{a}-{b}": v for (a, b), v in nh.items()}, ct={f"{a}-{b}": v for (a, b), v in ct.items()},
                   oc={f"{a}-{b}": v for (a, b), v in oc.items()}, direct={f"{a}-{b}": v for (a, b), v in direct.items()}, dv={f"{a}-{b}": v for (a, b), v in dv.items()},
                   perf={f"{a}-{b}-{c}": v for (a, b, c), v in perf.items()}, san={f"{a}-{b}": v for (a, b), v in san.items()}), f, indent=1)
with open(os.path.join(GEN, "numbers_auto.tex"), "w") as f:
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(macros)} macros; ctest keys {sorted(ct)}; onecore {len(oc)}; perf cells {len(perf)}")
