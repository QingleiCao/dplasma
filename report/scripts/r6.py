#!/usr/bin/env python3
"""Numbers, tables, figure and embedded CSV of revision 6: master b32ababb + PaRSEC 301bae27 ("base") against the head 4cbc8396 + PaRSEC e444c780.
usage: r6.py <r6 directory> <report directory>. Only relative performance is written: every rate is divided by the median of master's runs of that configuration."""
import sys, re, glob, os, statistics as st, random, csv, collections
D, OUT = sys.argv[1], sys.argv[2]
REC = re.compile(r'(cpu-[abd]|mn-[ab]|gpu[12]),([\w-]+),([^,]+),(base|head),(\d+),([\d.]*),([\d.]*)[^,]*,(\d+),([\d.]+),(\d+),(\d+)')
rows = []
for tag in ("cpu-a", "cpu-b", "cpu-d", "mn-a", "mn-b", "gpu1", "gpu2"):
    p = f"{D}/{tag}.csv"
    if not os.path.exists(p): continue
    for m in REC.finditer(re.sub(r'\n(?=[\d.]+,\d+,[\d.]+,\d+,\d+)', ' ', open(p).read())):
        t, node, cf, v, rep, tm, gf, rc, ld, ok, bad = m.groups()
        rows.append(dict(tag=t, node=node, cf=cf, v=v, rep=int(rep), gf=float(gf) if gf else None, rc=int(rc), ok=int(ok), bad=int(bad)))
runs = collections.OrderedDict()
for r in rows:
    if r["cf"].endswith("-x"): continue
    runs.setdefault((r["tag"], r["node"], r["cf"]), {"base": [], "head": []})
    if r["rep"] > 0: runs[(r["tag"], r["node"], r["cf"])][r["v"]].append(r)
def perm(a, b, n=20000, seed=191):
    rnd = random.Random(seed); pool = a + b; obs = abs(st.mean(a) - st.mean(b)); k = 0
    for _ in range(n):
        rnd.shuffle(pool)
        if abs(st.mean(pool[:len(a)]) - st.mean(pool[len(a):])) >= obs - 1e-12: k += 1
    return (k + 1) / (n + 1)
KN = dict(potrf="dpotrf", gemm="dgemm", geqrf="dgeqrf", getrf_nopiv="dgetrf\\_nopiv", potrf_dtd="dpotrf\\_dtd", zpotrf="zpotrf")
PL = {"cpu-a": "one node, 14 cores", "cpu-b": "one node, 14 cores", "cpu-d": "one node, 14 cores", "mn-a": "two nodes, a00, b04", "mn-b": "two nodes, histamine2, 3", "gpu1": "V100", "gpu2": "V100"}
res = []
for (tag, node, cf), d in runs.items():
    b = [r["gf"] for r in d["base"] if r["gf"] and r["rc"] == 0]; h = [r["gf"] for r in d["head"] if r["gf"] and r["rc"] == 0]
    fail = sum(1 for v in d.values() for r in v if r["rc"] or not r["gf"])
    if len(b) < 3 or len(h) < 3: res.append(dict(tag=tag, node=node, cf=cf, n=(len(b), len(h)), fail=fail, b=b, h=h, chg=None)); continue
    mb = st.median(b)
    res.append(dict(tag=tag, node=node, cf=cf, n=(len(b), len(h)), fail=fail, b=[x / mb for x in b], h=[x / mb for x in h], chg=100 * (st.median(h) / mb - 1), mean=100 * (st.mean(h) / st.mean(b) - 1),
                    rb=100 * (max(b) - min(b)) / mb, rh=100 * (max(h) - min(h)) / st.median(h), p=perm(b, h)))
def sg(x, k=1): return f"${0:.{k}f}$" if round(x, k) == 0 else f"${x:+.{k}f}$"
def name(cf):
    m = re.match(r"(\w+?)(-\dg|-4r)?-N(\d+)-nb(\d+)", cf); g = m.group(2) or ""
    return "\\code{" + KN[m.group(1)] + "}" + (f", {g[1]} GPU{'s' if g[1] != '1' else ''}" if g.endswith("g") else "") + f", $N{{=}}{int(m.group(3)):,}$".replace(",", "{,}").replace("{,} $N", ", $N") + f", $nb{{=}}{m.group(4)}$"
os.makedirs(f"{OUT}/gen", exist_ok=True)
with open(f"{OUT}/gen/r6_perf.tex", "w") as f:
    last = None
    for r in res:
        if r["tag"][:4] != last and last: f.write("\\addlinespace\n")
        last = r["tag"][:4]
        if r["chg"] is None: f.write(f"{PL[r['tag']]} & {name(r['cf'])} & {min(r['n'])} & \\multicolumn{{5}}{{c}}{{{r['fail']} of the runs did not finish}}\\\\\n"); continue
        n = str(r["n"][0]) if r["n"][0] == r["n"][1] else f"{r['n'][0]}/{r['n'][1]}"
        f.write(f"{PL[r['tag']]} & {name(r['cf'])} & {n} & {sg(r['chg'])} & {sg(r['mean'])} & {r['rb']:.1f} & {r['rh']:.1f} & {format(r['p'], '.2f') if r['p'] >= .005 else '$<$0.01'}{'$^*$' if r['p'] <= .05 else ''}\\\\\n")
with open(f"{OUT}/gen/r6_runs.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["machine", "configuration", "build", "dplasma", "parsec", "run", "rate_relative_to_median_of_master"])
    for r in res:
        for v, sha, par in (("b", "b32ababb", "301bae27"), ("h", "4cbc8396", "e444c780")):
            for i, x in enumerate(r[v], 1): w.writerow([r["node"], r["cf"], "master" if v == "b" else "head", sha, par, i, f"{x:.4f}" if r["chg"] is not None else ""])
ok = [r for r in res if r["chg"] is not None]; M = {}
def grp(k, sel):
    g = [r for r in ok if sel(r)]
    if g: M[k + "N"] = len(g); M[k + "Min"] = sg(min(r["mean"] for r in g)); M[k + "Max"] = sg(max(r["mean"] for r in g)); M[k + "Sig"] = sum(r["p"] <= .05 for r in g); M[k + "Runs"] = sum(sum(r["n"]) for r in g)
small = lambda r: r["tag"] == "cpu-d"
grp("RsAll", lambda r: 1); grp("RsCpu", lambda r: r["tag"] in ("cpu-a", "cpu-b")); grp("RsSmall", small); grp("RsMn", lambda r: r["tag"][:2] == "mn"); grp("RsGpuPtg", lambda r: r["tag"][:3] == "gpu" and "dtd" not in r["cf"]); grp("RsGpuDtd", lambda r: r["tag"][:3] == "gpu" and "dtd" in r["cf"])
for r in ok:
    if r["tag"][:3] == "gpu" and r["cf"].startswith("potrf_dtd-2g"): M["RsGpuDtdTwo"] = sg(r["mean"]); M["RsGpuDtdTwoP"] = f"{r['p']:.2f}" if r["p"] >= .01 else "<0.01"
mn = [max(r["rb"], r["rh"]) for r in ok if r["tag"][:2] == "mn"]
if mn: M["RsMnRange"] = f"{max(mn):.0f}"
q = [r for r in ok if r["tag"] == "mn-b"]
if q: M["RsMnQMin"], M["RsMnQMax"], M["RsMnQRange"] = sg(min(r["mean"] for r in q)), sg(max(r["mean"] for r in q)), f"{max(max(r['rb'], r['rh']) for r in q):.0f}"
z = [r for r in ok if r["tag"][:3] == "gpu" and "dtd" not in r["cf"] and r["p"] <= .05]; M["RsPtgNote"] = "" if not z else "; the only change with $p\\le0.05$ is a gain, " + ", ".join(f"{name(r['cf'])} ({sg(r['mean'])}\\,\\%, $p={r['p']:.2f}$)" for r in z); assert len(z) <= 1 and all(r["mean"] > 0 for r in z)
M["RsFail"] = sum(r["fail"] for r in res); M["RsRepMin"] = min((min(r["n"]) for r in ok), default=0); M["RsRepMax"] = max((max(r["n"]) for r in ok), default=0)
for r in ok:
    if small(r) and r["cf"].startswith("gemm-N4000-nb40"): M["RsGemmForty"] = sg(r["mean"]); M["RsGemmFortyP"] = f"{r['p']:.2f}" if r["p"] >= .01 else "<0.01"
    if small(r) and "nb80" in r["cf"]: M["RsGemmEighty"], M["RsGemmEightyP"] = sg(r["mean"]), f"{r['p']:.2f}"
    if small(r) and r["cf"].startswith("potrf-N"): M["RsPotrfSmall"], M["RsPotrfSmallP"], M["RsPotrfSmallRange"] = sg(r["mean"]), f"{r['p']:.2f}", f"{max(r['rb'], r['rh']):.0f}"
ins = collections.defaultdict(list)
for s in glob.glob(f"{D}/cpu-d/instr-*.stat"):
    m = re.search(r"^(\d+),,instructions", open(s).read(), re.M)
    if m: ins["base" if "-base-" in s else "head"].append(int(m.group(1)))
if ins["base"] and ins["head"]:
    b, h = st.mean(ins["base"]), st.mean(ins["head"]); M["RsInstr"] = sg(100 * (h / b - 1), 2)
chk = [r for r in rows if r["cf"].endswith("-x")]
for v, k in (("base", "RsChkBase"), ("head", "RsChkHead")):
    c = [r for r in chk if r["v"] == v]; M[k] = f"{sum(r['rc'] == 0 and r['ok'] > 0 and r['bad'] == 0 for r in c)} of {len(c)}"
# GPU suites: status and residual lines of every test, by name ("one", "two": DPLASMA's tests; "parsec": PaRSEC's own)
def suite(v):
    stt, resid = {}, collections.defaultdict(list)
    for t in ("one", "two", "parsec"):
        p = f"{D}/gpusuite-{t}/ctest-{v}.log"
        if not os.path.exists(p): continue
        num, first = {}, set(stt)
        for l in open(p, errors="replace"):
            m = re.match(r"\s*Start\s+(\d+): (\S+)", l)
            if m: num[m.group(1)] = m.group(2); continue
            m = re.match(r"\s*\d+/\d+ Test\s+#\d+: (\S+) \.*(.*)", l)
            if m and (t == "parsec") != m.group(1).startswith("dplasma") and m.group(1) not in first: stt[m.group(1)] = next((w for w in ("Passed", "Skipped", "Failed", "Not Run", "Timeout", "Exception") if w in m.group(2)), m.group(2).strip()); continue
            m = re.match(r"(\d+): (.*)", l)
            if m and "||" in l and "=" in l and num.get(m.group(1), "").startswith("dplasma") and num[m.group(1)] not in first: resid[num[m.group(1)]].append(m.group(2).strip())
    return stt, resid
sb, rb_ = suite("base"); sh, rh_ = suite("head")
for K, d in (("Base", sb), ("Head", sh)):
    for g, sel in (("Dp", lambda n: n.startswith("dplasma")), ("Pa", lambda n: not n.startswith("dplasma"))):
        x = [w for n, w in d.items() if sel(n)]; M[f"RsGpu{g}{K}"] = f"{sum(w == 'Passed' for w in x)} of {len(x)}"; sk = sum(w == "Skipped" for w in x); M[f"RsGpu{g}{K}Skip"] = sk
        print(K, g, collections.Counter(x), [n for n, w in d.items() if sel(n) and w not in ("Passed", "Skipped")][:12])
with open(f"{OUT}/gen/r6_tests.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["test", "master_b32ababb", "head_4cbc8396"]); [w.writerow([n, sb.get(n, "no such test"), sh.get(n, "no such test")]) for n in sorted(set(sb) | set(sh))]
com = [t for t in rb_ if t in rh_]; dif = [t for t in com if rb_[t] != rh_[t]]
M["RsGpuResTests"] = len(com); M["RsGpuResLines"] = f"{sum(len(rb_[t]) for t in com):,}".replace(",", "{,}"); M["RsGpuResDiff"] = len(dif); M["RsGpuResSame"] = len(com) - len(dif)
M["RsGpuResSameLines"] = f"{sum(len(rb_[t]) for t in com if t not in dif):,}".replace(",", "{,}")
print("GPU residuals", len(com), "tests, differ", [(t, next(((a, b) for a, b in zip(rb_[t], rh_[t]) if a != b), None)) for t in dif][:6])
with open(f"{OUT}/gen/r6_numbers.tex", "w") as f:
    for k, v in sorted(M.items()): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
with open(f"{OUT}/gen/r6_checks.csv", "w", newline="") as f:  # the 226 runs of extra.sh: exit code, checks passed and failed
    w = csv.writer(f); w.writerow(["set", "run", "exit_code_master", "exit_code_head", "checks_passed_master", "checks_passed_head", "checks_failed_master", "checks_failed_head"])
    for k in ("4rd", "4rz", "loop", "lap"):
        a, b = ({r["run"]: r for r in csv.DictReader(open(f"{D}/../logs/extras-{v}-{k}.csv"))} for v in ("base", "head"))
        for x in a: w.writerow([k, x] + [q[x][c] for c in ("rc", "good", "bad") for q in (a, b)])
# one to eight A100s (gen/tab_g8.tex, written by g8.py for revision 5) without the runs of a PaRSEC setting that the pull request does not use: columns 7 and 12
with open(f"{OUT}/gen/tab_g8_builds.tex", "w") as f:
    for l in open(f"{OUT}/gen/tab_g8.tex"):
        c = l.rstrip("\n").removesuffix("\\\\").split(" & ")
        if len(c) > 1: assert len(c) == 13; l = " & ".join(c[:7] + c[8:12]) + "\\\\\n"
        f.write(l)
def fig():
    sys.path.insert(0, f"{OUT}/scripts"); os.environ.setdefault("MPLCONFIGDIR", "/tmp")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.font_manager as fm
    for q in glob.glob(f"{OUT}/scripts/fonts/*.otf"): fm.fontManager.addfont(q)
    plt.style.use(f"{OUT}/scripts/paper.mplstyle")
    # one row per configuration, rates relative to the mean of master's runs, so that the black mark is the number printed at the right
    G = [("One node, 14 cores, usual tiles", ("cpu-a", "cpu-b")), ("One node, 14 cores, small tiles", ("cpu-d",)), ("Two nodes, 1 GbE", ("mn-b",)), ("V100 GPUs", ("gpu1", "gpu2"))]
    def nm(r):
        m = re.match(r"(\w+?)(-\dg|-4r)?-N(\d+)-nb(\d+)", r["cf"]); q = m.group(2) or ""
        return KN[m.group(1)].replace("\\", "") + (f" on {q[1]} GPU" + ("s" if q[1] != "1" else "") if q.endswith("g") else "") + f", N={int(m.group(3)):,}, nb={m.group(4)}"
    rows_ = [(t, [r for k in tags for r in ok if r["tag"] == k and not (k[:3] == "gpu" and "dtd" in r["cf"])]) for t, tags in G]; n = sum(len(x) for _, x in rows_)
    f_, ax = plt.subplots(figsize=(5.48, 0.175 * (n + 1.45 * len(G)) + 0.6)); y = 0; ys, names = [], []; first = True; tr = ax.get_yaxis_transform()
    for title, x in rows_:
        ax.text(-.015, y, title, transform=tr, ha="right", va="center", fontsize=8, fontweight="bold"); y += 1.05
        for r in x:
            mb = st.mean(r["b"]); b = [100 * (v / mb - 1) for v in r["b"]]; h = [100 * (v / mb - 1) for v in r["h"]]; c = 100 * (st.mean(r["h"]) / mb - 1); assert abs(c - r["mean"]) < 1e-6
            ys.append(y); names.append(nm(r))
            ax.plot(b, [y - .17] * len(b), "|", color="#D55E00", ms=5, mew=.9, label="master, one run" if first else None, zorder=2)
            ax.plot(h, [y + .17] * len(h), "o", color="#0072B2", ms=2.6, mew=0, alpha=.75, label="head, one run" if first else None, zorder=3)
            ax.plot([c] * 2, [y - .38, y + .38], "-", color="black", lw=1.3, label="mean of head's runs" if first else None, zorder=4); first = False
            ax.text(1.075, y, ("0.0" if round(c, 1) == 0 else f"{c:+.1f}").replace("-", "\u2212"), transform=tr, ha="right", va="center", fontsize=8, fontweight="bold" if r["p"] <= .05 else "normal")
            if r["p"] <= .05: ax.text(1.08, y, "*", transform=tr, ha="left", va="center", fontsize=8, fontweight="bold")
            y += 1
        y += .4
    ax.text(1.075, -.05, "change of\nthe mean (%)", transform=tr, ha="right", va="bottom", fontsize=8)
    ax.set_yticks(ys, names); ax.set_ylim(y - .8, -.6); ax.axvline(0, color="0.4", lw=.6, zorder=1); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0, labelsize=8)
    ax.set_xlabel("\u2190 slower        rate of a run relative to the mean of master's runs (%)        faster \u2192"); ax.legend(loc="lower center", bbox_to_anchor=(.4, 1.0), ncol=3, handletextpad=.4, columnspacing=1.6)
    f_.savefig(f"{OUT}/figs/fig_r6.pdf", bbox_inches="tight", pad_inches=.02); f_.savefig(f"{OUT}/figs/fig_r6.png", dpi=200, bbox_inches="tight", pad_inches=.02)
if len(sys.argv) > 3: fig()
for r in res: print(r["node"], r["cf"], r["n"], "fail", r["fail"], "" if r["chg"] is None else f"median {r['chg']:+.2f}% mean {r['mean']:+.2f}% range {r['rb']:.1f}/{r['rh']:.1f} p {r['p']:.3f}")
print(M)
