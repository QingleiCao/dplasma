#!/usr/bin/env python3
"""Second generator of the combined report: the pull request has two commits, and each was measured against the one before it.

  make_report.py (this directory)           master -> PaRSEC update      -> gen/numbers_auto.tex, gen/tab_*.tex, figs/fig_change.pdf
  <shape>/report/scripts/make_report.py     PaRSEC update -> shapes      -> <shape>/report/gen/..., <shape>/report/figs/fig_change.pdf
  this script                               runs the second one, copies its output here with every macro prefixed by "Sh"
                                            (gen/shape_numbers.tex, gen/shape_tab_*.tex, figs/fig_change_shape.pdf), and adds
                                            the runs that put master, the update and the shapes side by side
                                            (logs/slow*.csv, logs/slowcpu.csv, logs/slow5/*.stat) -> gen/numbers_three.tex, gen/tab_three.tex

<shape> is ../../../build-jdf-shape where the measurements were made, and ../../shape on the report branch.
"""
import os, re, sys, glob, csv, random, shutil, subprocess, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.normpath(os.path.join(HERE, "..", ".."))
LOGS = os.path.join(T, "logs"); GEN = os.path.join(T, "report", "gen"); FIGS = os.path.join(T, "report", "figs")
SHAPE = next((p for p in (os.environ.get("SHAPE_ROOT", ""), os.path.join(T, "..", "build-jdf-shape"), os.path.join(T, "shape")) if p and os.path.isdir(os.path.join(p, "report"))), None)
assert SHAPE, "the shape measurements were not found"
SHAPE = os.path.normpath(SHAPE)

# ---------------------------------------------------------------- second commit: regenerate, prefix, copy
if "--no-regen" not in sys.argv:
    subprocess.run([sys.executable, os.path.join(SHAPE, "report", "scripts", "make_report.py")], check=True)
src = open(os.path.join(SHAPE, "report", "gen", "numbers_auto.tex")).read()
names = re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}", src, re.M)
pat = re.compile(r"\\(" + "|".join(sorted(names, key=len, reverse=True)) + r")(?![A-Za-z])")
open(os.path.join(GEN, "shape_numbers.tex"), "w").write(pat.sub(lambda mo: "\\Sh" + mo.group(1), src))
for t in ("tab_perf", "tab_suites", "tab_sweep"):
    shutil.copy(os.path.join(SHAPE, "report", "gen", t + ".tex"), os.path.join(GEN, "shape_" + t + ".tex"))
shutil.copy(os.path.join(SHAPE, "report", "figs", "fig_change.pdf"), os.path.join(FIGS, "fig_change_shape.pdf"))

# ---------------------------------------------------------------- the three builds side by side
macros = {}
def m(name, value):
    assert name.isalpha(), name
    macros[name] = str(value)
def pct(x, nd=1):
    return f"${x:+.{nd}f}$"
def rows(tag, phase, config):
    f = os.path.join(LOGS, tag + ".csv")
    return [r for r in csv.DictReader(open(f)) if r["phase"] == phase and r["config"] == config and r["rc"] == "0" and r["gflops"]]
def arms(q):
    return {a: [float(r["gflops"]) for r in q if r["arm"] == a] for a in "ONCS"}
def perm(a, b, n=20000):
    """two-sided permutation test of the difference of the means"""
    rnd = random.Random(20261220); obs = abs(st.mean(a) - st.mean(b)); pool = a + b; k = len(a); hit = 0
    for _ in range(n):
        rnd.shuffle(pool)
        if abs(st.mean(pool[:k]) - st.mean(pool[k:])) >= obs - 1e-12: hit += 1
    return hit / n

# Arms: O = master (PaRSEC before), N and C = the PaRSEC update (one binary, two sets of runs), S = the update with shapes.
SETS = [("slow3", "timed", "gemm-4r-N10000-nb320", "Two nodes, 4 ranks: \\code{dgemm}", "MnGemm"),
        ("slow2", "timed", "potrf-4r-N12000-nb320", "Two nodes, 4 ranks: \\code{dpotrf}", "MnPotrf"),
        ("slow2", "timed", "gemm-1p-a00-N10000-nb320", "a00, one process, 8 cores: \\code{dgemm}", "AGemm"),
        ("slow2", "timed", "gemm-1p-caffeine-N10000-nb320", "caffeine, one process, 8 cores: \\code{dgemm}", "CGemm"),
        ("slowcpu", "timed", "gemm-N16000-nb320", "methane, 32 cores: \\code{dgemm}", "CpuGemm"),
        ("slowcpu", "timed", "geqrf-N20000-nb320", "methane, 32 cores: \\code{dgeqrf}", "CpuGeqrf")]
lines = []
for tag, phase, cfg, label, key in SETS:
    G = arms(rows(tag, phase, cfg)); n = len(G["O"])
    assert all(len(G[a]) == n for a in "ONCS"), (cfg, {a: len(G[a]) for a in G})
    mean = {a: st.mean(G[a]) for a in G}
    sd = st.mean([st.stdev(G[a]) / mean[a] for a in G]) * 100
    upd = G["N"] + G["C"]
    d1 = (st.mean(upd) / mean["O"] - 1) * 100; d2 = (mean["S"] / st.mean(upd) - 1) * 100; d3 = (mean["S"] / mean["O"] - 1) * 100; ds = (mean["C"] / mean["N"] - 1) * 100
    p1 = perm(G["O"], upd); p2 = perm(upd, G["S"]); p3 = perm(G["O"], G["S"])
    lines.append(f"{label} & {n} & {mean['O']:.1f} & {mean['N']:.1f} & {mean['C']:.1f} & {mean['S']:.1f} & {sd:.1f} & {pct(d1)} & {pct(d2)} & {pct(d3)}\\\\")
    m(f"Tri{key}N", n); m(f"Tri{key}Sd", f"{sd:.1f}")
    for a, nm in (("O", "Master"), ("N", "UpdA"), ("C", "UpdB"), ("S", "Shapes")): m(f"Tri{key}{nm}", f"{mean[a]:.1f}")
    m(f"Tri{key}StepOne", pct(d1)); m(f"Tri{key}StepTwo", pct(d2)); m(f"Tri{key}Both", pct(d3)); m(f"Tri{key}Self", pct(ds))
    m(f"Tri{key}POne", f"{p1:.2f}"); m(f"Tri{key}PTwo", f"{p2:.2f}"); m(f"Tri{key}PBoth", f"{p3:.2f}")
    m(f"Tri{key}Low", pct(min((min(G[a]) / st.median(G[a]) - 1) * 100 for a in "ON")))   # the lowest single run of master or the update, against its median
open(os.path.join(GEN, "tab_three.tex"), "w").write("\n".join(lines) + "\n\\bottomrule\n")
both = [float(macros[k].strip("$")) for k in macros if re.fullmatch(r"Tri\w+Both", k)]
m("TriBothMin", pct(min(both))); m("TriBothMax", pct(max(both))); m("TriSets", len(SETS))
m("TriRunsMin", min(int(macros[k]) for k in macros if re.fullmatch(r"Tri\w+N", k))); m("TriRunsMax", max(int(macros[k]) for k in macros if re.fullmatch(r"Tri\w+N", k)))
m("TriSelfMax", f"{max(abs(float(macros[k].strip('$'))) for k in macros if re.fullmatch(r'Tri\w+Self', k)):.1f}")
m("TriTests", 3 * len(SETS))
allp = [float(macros[k]) for k in macros if re.fullmatch(r"Tri\w+P(One|Two|Both)", k)]
m("TriPMin", f"{min(allp):.2f}"); m("TriPMinKey", min((k for k in macros if re.fullmatch(r"Tri\w+P(One|Two|Both)", k)), key=lambda k: float(macros[k])))

# the first batch of the two-node dgemm (16 runs per arm), before the batch of 40
G = arms(rows("slow", "timed", "gemm-4r-N10000-nb320"))
m("FirstN", len(G["O"]))
for a, nm in (("O", "Master"), ("N", "UpdA"), ("C", "UpdB"), ("S", "Shapes")): m(f"First{nm}", f"{st.mean(G[a]):.1f}")
m("FirstSelf", f"{abs(st.mean(G['C']) / st.mean(G['N']) - 1) * 100:.1f}")

# every rank of the two-node dgemm under perf stat: counters summed over the four ranks of a run, mean over the runs of an arm
C = {}
for f in glob.glob(os.path.join(LOGS, "slow5", "*-stat-*-r*.net.*.stat")):
    mo = re.search(r"-stat-([ONCS])-r(\d+)\.net\.", os.path.basename(f)); a, r = mo.group(1), int(mo.group(2))
    for ln in open(f):
        p = ln.split(",")
        if len(p) > 3 and p[2] in ("instructions:u", "cycles:u", "instructions:k", "cycles:k"):
            C.setdefault(p[2], {}).setdefault(a, {}).setdefault(r, []).append(float(p[0]))
if C:
    def tot(ev, a):
        v = C[ev][a]; assert all(len(x) == 4 for x in v.values()), (ev, a)
        return st.mean(sum(x) for x in v.values())
    m("PerfRanksRuns", len(C["instructions:u"]["O"]))
    iu = {a: tot("instructions:u", a) for a in "ONCS"}; cu = {a: tot("cycles:u", a) for a in "ONCS"}
    for a, nm in (("O", "Master"), ("N", "UpdA"), ("C", "UpdB"), ("S", "Shapes")): m(f"RankInstr{nm}", f"{iu[a] / 1e11:.3f}")
    upd = (iu["N"] + iu["C"]) / 2
    m("RankInstrStepOne", pct((upd / iu["O"] - 1) * 100, 2)); m("RankInstrStepTwo", pct((iu["S"] / upd - 1) * 100, 2)); m("RankInstrSelf", pct((iu["C"] / iu["N"] - 1) * 100, 2))
    m("RankCyclesSpread", f"{(max(cu.values()) / min(cu.values()) - 1) * 100:.1f}")
# sampled profile of the same runs: share of the samples in MKL, per arm (top 60 symbols of each rank)
sh = {}
for f in glob.glob(os.path.join(LOGS, "slow5", "*-record-*-r*.net.*.sym.txt")):
    a = re.search(r"-record-([ONCS])-r", os.path.basename(f)).group(1)
    mkl = sum(float(x) for x, dso in re.findall(r"^\s*([\d.]+)%\s+(\S+)", open(f).read(), re.M) if "mkl" in dso)
    sh.setdefault(a, []).append(mkl)
if sh:
    v = [st.mean(sh[a]) for a in sh]; m("RankMklMin", f"{min(v):.0f}"); m("RankMklMax", f"{max(v):.0f}")
m("HaveRanksPerf", 1 if C and sh else 0)

with open(os.path.join(GEN, "numbers_three.tex"), "w") as f:
    for k in sorted(macros): f.write(f"\\newcommand{{\\{k}}}{{{macros[k]}}}\n")
print("combine: shape macros", len(names), "| three-build macros", len(macros), "| shape root", SHAPE)
