#!/usr/bin/env python3
"""Turn the logs of build-parsec-bump/logs into the numbers, tables and figure of the report.

Inputs (../../logs relative to this script):
  cpu.csv, mn.csv, mnb.csv, gpum.csv, gpu.csv        A/B timings (one row per run), written by common.sh:onerun
  {cpu,dbg,gpum,gpu}/summary.txt, */ctest-*.log      test suites
  flake/summary.txt                                  repeated runs of dplasma_dgetrf_1d_mpi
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

def pct(x):
    """+1.2 / -3.2 with a real minus sign"""
    return f"${x:+.1f}$"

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
        line = re.sub(r"/home/qcao3/dplasma/build-parsec-bump/(src|cuda)-(before|after)/", "", line)
        line = re.sub(r":\d+(:\d+)?:", ":", line)
        out[line] = out.get(line, 0) + 1
    return out
wb, wa = warnset("before"), warnset("after")
dep = {k: n for k, n in wa.items() if "deprecated (used by" in k}
new_other = sorted(k for k in wa if k not in wb and k not in dep)
m("DeprecNotes", sum(n for k, n in dep.items() if "parsec/parsec/" not in k))
m("DeprecNotesParsec", sum(n for k, n in dep.items() if "parsec/parsec/" in k))
m("NewCompilerWarnings", len(new_other))
m("NewCompilerWarningText", tex(new_other[0].split("warning: ")[-1]) if new_other else "none")
m("NewCompilerWarningFile", tex(new_other[0].split(":")[0]) if new_other else "")
SRC = os.path.join(T, "src-after", "src")
jdfs = sorted(glob.glob(os.path.join(SRC, "*.jdf")))
uses = sum(len(re.findall(r"\b(?:type|layout|count|displ)(?:_remote|_data)?\s*=", open(f).read())) for f in jdfs)
with_dep = sum(1 for f in jdfs if re.search(r"\b(?:type|layout|count|displ)(?:_remote|_data)?\s*=", open(f).read()))
m("JdfTotal", len(jdfs)); m("JdfWithDeprecated", with_dep)   # (a count of uses by regex also matched global declarations and BODY [type=CUDA]: not reported)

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

# flake: sum the blocks of logs/flake/summary.txt
fl = {}
for b, f, n in re.findall(r"dgetrf_1d_mpi (\S+): (\d+) failures of (\d+)", read("flake", "summary.txt")):
    fl.setdefault(b, [0, 0]); fl[b][0] += int(f); fl[b][1] += int(n)
if fl:
    for v, key in (("before", "Before"), ("after", "After")):
        f = fl[v][0] + fl[v + "-debug"][0]; n = fl[v][1] + fl[v + "-debug"][1]
        m(f"Flake{key}", f"{f} of {n:,}".replace(",", "{,}")); m(f"Flake{key}Pct", f"{100 * f / n:.2f}"); m("FlakeRunsEach", fl[v][1])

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
PLAT = [("methane-cpu", "Cpu", "One node, CPU (methane, 32 cores)"), ("a00+caffeine", "Mn", "Two nodes, 1 GbE (a00 + caffeine, 8 cores each)"),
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
PLATNAME = {"methane-a100": "one A100, methane", "guyot": "guyot", "methane-cpu": "methane", "a00+caffeine": "two nodes"}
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
m("PerfInsideSentence", "In every configuration the difference is smaller than the range of the runs of one of the two builds." if out == 0 else f"In {out} configurations the difference is larger than the range of the runs of either build (Table~\\ref{{tab:perf}}).")
m("PerfSmallTile", next(pct(d['change'] * 100) for d in done if d["config"] == "potrf-N20000-nb120"))
mn = [d for d in done if d["platform"] == "a00+caffeine"]
m("MnTimeMin", f"{min(d['time_before'] for d in mn):.0f}"); m("MnTimeMax", f"{max(d['time_before'] for d in mn):.0f}")
m("MnMaxRange", f"{max(max(d['range_before'], d['range_after']) for d in mn) * 100:.0f}")
ab = [d for d in S if aborted(d)]
m("AbortConfigs", len(ab)); m("AbortList", "; ".join(f"\\code{{{tex(d['config'])}}} ({PLATNAME.get(d['platform'], d['platform'])})" for d in ab) if ab else "none")
for key, tag in (("GpumcJob", "gpumc"), ("GuyotJob", "gpu"), ("GpumJob", "gpum")):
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
    left = [g for g in groups if g[0] in ("methane-cpu", "a00+caffeine")]; right = [g for g in groups if g not in left]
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
    fig.legend(h, ["baseline (PaRSEC 301bae27): min to max of its runs", "updated (PaRSEC 505a6312): median, min to max"], loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    ft.save(fig, os.path.join(FIGS, "fig_change"))
figure()
print("macros:", len(macros), "| configs:", len(done), "| guyot:", macros["HaveGuyot"])
