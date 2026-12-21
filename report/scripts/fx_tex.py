#!/usr/bin/env python3
"""Writes gen/<name>_numbers.tex and gen/<name>_*.tex (table bodies) for the three reports from the job logs.
usage: fx_tex.py <fix1|fix2|fix3>"""
import os, re, sys, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fx
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); G = os.path.join(R, "gen")
def pm(x, d=1):
    s = f"{abs(x):.{d}f}"
    return ("$-$" if x < 0 and float(s) != 0 else "+" if x > 0 and float(s) != 0 else "") + s
def star(a): return "*" if a.get("p", 1) <= 0.05 else ""
def cfgname(c):
    m = re.match(r"(gemm|potrf_dtd|potrf)-(\d+)g-N(\d+)-nb(\d+)", c)
    k = {"gemm": r"\code{dgemm}", "potrf": r"\code{dpotrf}", "potrf_dtd": r"\code{dpotrf\_dtd}"}[m.group(1)]
    return k, int(m.group(2)), int(m.group(3)), int(m.group(4))
class Out:
    def __init__(s, name): s.name = name; s.m = []
    def mac(s, k, v): s.m.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    def table(s, suffix, rows): open(os.path.join(G, f"{s.name}_{suffix}.tex"), "w").write("\n".join(rows) + "\n")
    def close(s): open(os.path.join(G, f"{s.name}_numbers.tex"), "w").write("\n".join(s.m) + "\n"); print(f"{s.name}: {len(s.m)} macros")
def ctest(res, lab):
    for ln in res["ctest"]:
        m = re.match(rf"ctest {lab} rc=(\d+) \| (\d+)% tests passed, (\d+) tests failed out of (\d+)", ln)
        if m: return f"{int(m.group(4)) - int(m.group(3))} of {m.group(4)}"
    return "not run"
def cpusuite(v):
    f = os.path.join(fx.T, "logs", "cpusuite", "summary.txt")
    if os.path.exists(f):
        for ln in open(f):
            m = re.match(rf"ctest cpu {v} rc=(\d+) \| (\d+)% tests passed, (\d+) tests failed out of (\d+)", ln)
            if m: return f"{int(m.group(4)) - int(m.group(3))} of {m.group(4)}"
    return "not run"
def checks(res, arms=None):
    c = [x for x in res["checks"] if arms is None or x["arm"] in arms]
    return sum(x["ok"] for x in c), len(c)

def fix1():
    o = Out("fix1"); r = fx.report("f1", "M")
    rows = []; chg = []
    for e in r["configs"]:
        k, g, n, nb = cfgname(e["config"]); M, F = e["arms"]["M"], e["arms"]["F"]; chg.append((F["chg"], g, n, nb))
        rows.append(f"{g} & {n} & {nb} & {M['n']} & {M['gf']/1000:.1f} & {F['gf']/1000:.1f} & {pm(F['chg'])}{star(F)} & {e['sd']:.1f} & {F['gib']:.1f} & {F['reg']:.1f} + {F['unreg']:.1f} & {M['e2e']:.1f} & {F['e2e']:.1f}\\\\")
        tag = {(8, 80000, 1000): 'Eight', (4, 60000, 1000): 'Four', (2, 40000, 1000): 'Two', (1, 30000, 1000): 'One', (1, 60000, 1000): 'OneBig', (8, 60000, 500): 'EightHalf'}[(g, n, nb)]
        for a, x in (("M", M), ("F", F)):
            o.mac(f"Fa{tag}{a}Tf", f"{x['gf']/1000:.1f}"); o.mac(f"Fa{tag}{a}EE", f"{x['e2e']:.1f}"); o.mac(f"Fa{tag}{a}Min", f"{x['min']/1000:.1f}"); o.mac(f"Fa{tag}{a}Max", f"{x['max']/1000:.1f}")
        o.mac(f"Fa{tag}Chg", pm(F["chg"])); o.mac(f"Fa{tag}Reg", f"{F['reg']:.1f}"); o.mac(f"Fa{tag}Unreg", f"{F['unreg']:.1f}"); o.mac(f"Fa{tag}Gib", f"{F['gib']:.1f}")
    o.table("perf", rows)
    o.mac("FaChgMin", pm(min(c[0] for c in chg))); o.mac("FaChgMax", pm(max(c[0] for c in chg))); o.mac("FaConfigs", len(chg)); o.mac("FaFails", r["fails"])
    o.mac("FaRuns", sum(a["n"] for e in r["configs"] for a in e["arms"].values()))
    ok, n = checks(r, "F"); o.mac("FaCheckF", f"{ok} of {n}"); ok, n = checks(r, "M"); o.mac("FaCheckM", f"{ok} of {n}")
    o.mac("FaSuiteGpuM", ctest(r, "M")); o.mac("FaSuiteGpuF", ctest(r, "F")); o.mac("FaSuiteCpuF", cpusuite("dtd"))
    o.table("checks", [f"\\code{{{(c['config'].split('-')[0] if c['config'][0] == 's' else 'd' + c['config'].split('-')[0]).replace('_', chr(92) + '_')}}} & {c['g']} & {'master' if c['arm'] == 'M' else 'fix'} & {'pass' if c['ok'] else 'FAIL'} & {c['nreg']} & {c['gib']:.1f} & {c['reg'] + c['unreg']:.1f} & {c['wall']:.1f}\\\\" for c in r["checks"]])
    o.close()

def generic(name, tag, ref, pre, arms_all, suites):
    o = Out(name); r = fx.report(tag, ref)
    for e in r["configs"]:
        k, g, n, nb = cfgname(e["config"])
        key = re.sub(r"[^A-Za-z]", "", e["config"].split("-")[0].title()) + ["", "One", "Two", "", "Four", "", "", "", "Eight"][g] + "Nb" + {500: "Half", 1000: "", 2000: "Two"}[nb]
        key = key.replace("Nb", "") if nb == 1000 else key
        for a, x in e["arms"].items():
            o.mac(f"{pre}{key}{a}Tf", f"{x['gf']/1000:.1f}"); o.mac(f"{pre}{key}{a}EE", f"{x['e2e']:.1f}"); o.mac(f"{pre}{key}{a}N", x["n"]); o.mac(f"{pre}{key}{a}W", f"{x['power']:.0f}")
            if "chg" in x: o.mac(f"{pre}{key}{a}ChgAbs", f"{abs(x['chg']):.1f}")
            if "chg" in x: o.mac(f"{pre}{key}{a}Chg", pm(x["chg"])); o.mac(f"{pre}{key}{a}P", f"{x['p']:.3f}" if x["p"] >= 0.001 else "<0.001")
        o.mac(f"{pre}{key}Sd", f"{e['sd']:.1f}")
    o.mac(f"{pre}Fails", r["fails"]); o.mac(f"{pre}Runs", sum(a["n"] for e in r["configs"] for a in e["arms"].values()))
    ok, n = checks(r); o.mac(f"{pre}Check", f"{ok} of {n}")
    for lab, mac in suites: o.mac(mac, ctest(r, lab))
    return o, r

def fix2():
    o, r = generic("fix2", "f2", "P", "Fb", "OSPABD", (("S", "FbSuiteGpuS"), ("P", "FbSuiteGpuP"), ("B", "FbSuiteGpuB")))
    o.mac("FbSuiteCpuP", cpusuite("poll"))
    rows = []; tiles = []; dflt = []
    for e in r["configs"]:
        k, g, n, nb = cfgname(e["config"]); A = e["arms"]
        def cell(a): return (pm(A[a]["chg"]) + star(A[a])) if a in A and "chg" in A[a] else "--"
        row = f"{k} & {g} & {n} & {A['P']['n']} & {A['P']['gf']/1000:.1f} & {e['sd']:.1f} & {cell('A')} & {cell('B')} & {cell('D')}\\\\"
        (rows if nb == 1000 else tiles).append(row if nb == 1000 else f"{k} & {nb} & {n} & {A['P']['n']} & {A['P']['gf']/1000:.1f} & {e['sd']:.1f} & {cell('A')} & {cell('B')} & {cell('D')}\\\\")
        if "S" in A: dflt.append((A["S"]["chg"], A["S"]["p"], k, g))
    o.table("perf", rows); o.table("tiles", tiles)
    # the default of the branch (P) against the unchanged PaRSEC (S): P/S - 1, from S/P - 1
    inv = lambda c: (1 / (1 + c / 100) - 1) * 100
    o.mac("FbDefaultMin", pm(min(inv(c) for c, *_ in dflt))); o.mac("FbDefaultMax", pm(max(inv(c) for c, *_ in dflt))); o.mac("FbDefaultConfigs", len(dflt))
    o.mac("FbDefaultMinP", f"{min(p for _, p, *_ in dflt):.2f}")
    o.table("default", [f"{k} & {g} & {pm(inv(c))} & {p:.2f}\\\\" for c, p, k, g in dflt])
    for nm, arm in (("Five", "A"), ("Ten", "B"), ("Twenty", "D")):
        for kk in ("gemm", "potrf"):
            v = [e["arms"][arm]["chg"] for e in r["configs"] if e["config"].startswith(kk + "-") and arm in e["arms"] and "chg" in e["arms"][arm] and "nb1000" in e["config"]]
            if v: o.mac(f"Fb{kk.title()}{nm}Min", pm(min(v))); o.mac(f"Fb{kk.title()}{nm}Max", pm(max(v)))
    cg = fx.callgraphs("f5") if os.path.exists(os.path.join(fx.T, "logs", "f5.csv")) else []
    rows = []
    for cfg in dict.fromkeys(e["config"] for e in cg):
        k, g, n, nb = cfgname(cfg)
        for arm, nm in (("P", "off"), ("B", "10\\,µs")):
            v = [e for e in cg if e["config"] == cfg and e["arm"] == arm]
            if not v: continue
            f = lambda key: st.mean(e[key] for e in v)
            rows.append(f"{k if arm == 'P' else ''} & {g if arm == 'P' else ''} & {nm} & {len(v)} & {f('gf')/1000:.1f} & {f('query'):.0f} & {f('rwlock'):.0f} & {f('libcuda'):.0f} & {f('backoff'):.0f}\\\\")
            key = re.sub(r"[^A-Za-z]", "", cfg.split("-")[0].title()) + ["", "One", "Two", "", "Four", "", "", "", "Eight"][g]
            o.mac(f"FbCg{key}{arm}Lock", f"{f('rwlock'):.0f}"); o.mac(f"FbCg{key}{arm}Query", f"{f('query'):.0f}"); o.mac(f"FbCg{key}{arm}Wait", f"{f('backoff'):.0f}"); o.mac(f"FbCg{key}{arm}Lib", f"{f('libcuda'):.0f}")
    o.table("cg", rows)
    o.close()

NAMES = {"S": "\\code{505a6312}", "R": "branch, defaults", "U": "branch, no registration", "H": "branch, held from allocation", "G": "branch, held after the fill"}
def fix3():
    o, r = generic("fix3", "f3", "S", "Fc", "SRUH", (("S", "FcSuiteGpuS"), ("R", "FcSuiteGpuR"), ("U", "FcSuiteGpuU")))
    o.mac("FcSuiteCpuR", cpusuite("reg"))
    rows = []; dchg = []; uchg = []
    for e in r["configs"]:
        k, g, n, nb = cfgname(e["config"]); A = e["arms"]
        for a in "SRU":
            if a not in A: continue
            x = A[a]
            rows.append(f"{k if a == 'S' else ''} & {g if a == 'S' else ''} & {n if a == 'S' else ''} & {NAMES[a]} & {x['n']} & {x['gf']/1000:.1f} & {(pm(x['chg']) + star(x)) if 'chg' in x else ''} & {x['nreg']} & {x['reg'] + x['unreg']:.1f} & {x['e2e']:.1f}\\\\")
        rows.append("\\addlinespace")
        dchg.append((A["R"]["chg"], A["R"]["p"])); uchg.append(A["U"]["chg"])
    o.table("perf", rows[:-1])
    o.mac("FcDefaultMin", pm(min(c for c, _ in dchg))); o.mac("FcDefaultMax", pm(max(c for c, _ in dchg))); o.mac("FcDefaultMinP", f"{min(p for _, p in dchg):.2f}"); o.mac("FcDefaultConfigs", len(dchg))
    o.mac("FcNoregMin", pm(min(uchg))); o.mac("FcNoregMax", pm(max(uchg)))
    by = {}
    for c in r["checks"]: by.setdefault((c["config"], c["g"]), {}).setdefault(c["arm"], []).append(c)
    def checkrows(by, pre, arms):
        rows = []
        for (cfg, g), A in sorted(by.items(), key=lambda kv: (kv[0][0].split('-')[0] != 'potrf', -kv[0][1])):
            k = cfg.split("-")[0]; n = re.search(r"N(\d+)", cfg).group(1); first = True
            for a in arms:
                if a not in A: continue
                v = A[a]; key = re.sub(r"[^A-Za-z]", "", k.title()) + ["", "One", "Two", "", "Four", "", "", "", "Eight"][g]
                w = st.mean(x["wall"] for x in v); rg = st.mean(x["reg"] + x["unreg"] for x in v)
                o.mac(f"{pre}{key}{a}Wall", f"{w:.1f}"); o.mac(f"{pre}{key}{a}Reg", f"{rg:.1f}"); o.mac(f"{pre}{key}{a}Nreg", v[0]["nreg"]); o.mac(f"{pre}{key}{a}Gib", f"{v[0]['gib']:.1f}")
                kk = "\\code{d" + k.replace("_", "\\_") + "}"
                rows.append(f"{kk if first else ''} & {g if first else ''} & {n if first else ''} & {NAMES[a]} & {sum(x['ok'] for x in v)} of {len(v)} & {v[0]['nreg']} & {v[0]['gib']:.1f} & {rg:.1f} & {w:.1f}\\\\"); first = False
            rows.append("\\addlinespace")
        return rows[:-1]
    o.table("checks", checkrows(by, "FcX", "SRUH"))
    # registrations held by the tester, after the first fill (G) and from allocation (H): job f3b
    if os.path.exists(os.path.join(fx.T, "logs", "f3b.csv")):
        r2 = fx.report("f3b", "S"); rows = []
        for e in r2["configs"]:
            k, g, n, nb = cfgname(e["config"]); A = e["arms"]; key = ["", "One", "Two", "", "Four", "", "", "", "Eight"][g]
            for a in "SGH":
                if a not in A: continue
                x = A[a]
                o.mac(f"FcH{key}{a}Tf", f"{x['gf']/1000:.1f}"); o.mac(f"FcH{key}{a}EE", f"{x['e2e']:.1f}"); o.mac(f"FcH{key}{a}Wall", f"{x['wall']:.1f}"); o.mac(f"FcH{key}{a}Reg", f"{x['reg'] + x['unreg']:.1f}")
                if "chg" in x: o.mac(f"FcH{key}{a}Chg", pm(x["chg"])); o.mac(f"FcH{key}{a}P", f"{x['p']:.2f}"); o.mac(f"FcH{key}{a}ChgAbs", f"{abs(x['chg']):.1f}")
                rows.append(f"{k if a == 'S' else ''} & {g if a == 'S' else ''} & {n if a == 'S' else ''} & {NAMES[a]} & {x['n']} & {x['gf']/1000:.1f} & {(pm(x['chg']) + star(x)) if 'chg' in x else ''} & {x['nreg']} & {x['reg'] + x['unreg']:.1f} & {x['wall']:.1f}\\\\")
            rows.append("\\addlinespace")
        o.table("heldperf", rows[:-1])
        by2 = {}
        for c in r2["checks"]: by2.setdefault((c["config"], c["g"]), {}).setdefault(c["arm"], []).append(c)
        o.table("held", checkrows(by2, "FcG", "SGH"))
        ok, n = checks(r2); o.mac("FcHeldCheck", f"{ok} of {n}"); o.mac("FcHeldFails", r2["fails"]); o.mac("FcHeldRuns", sum(a["n"] for e in r2["configs"] for a in e["arms"].values()))
    o.close()
def c191():
    """The DTD tester commit on the head of ICLDisco/dplasma#191 (job f6.sh): M = master, S = cde754a7, F = the head with the commit."""
    o = Out("c191"); r = fx.report("f6", "S")
    rows = []; chg = []; sep = True
    for e in r["configs"]:
        k, g, n, nb = cfgname(e["config"]); A = e["arms"]; S, F = A["S"], A["F"]; chg.append(F["chg"]); sep = sep and bool(F.get("sep"))
        m = f"{A['M']['gf']/1000:.1f}" if "M" in A else "--"
        rows.append(f"{g} & {n} & {nb} & {F['n']} & {m} & {S['gf']/1000:.1f} & {F['gf']/1000:.1f} & {pm(F['chg'])}{star(F)} & {e['sd']:.1f} & {F['gib']:.1f} & {F['reg']:.1f} + {F['unreg']:.1f} & {S['e2e']:.1f} & {F['e2e']:.1f}\\\\")
        tag = {(8, 80000, 1000): 'Eight', (4, 60000, 1000): 'Four', (2, 40000, 1000): 'Two', (1, 30000, 1000): 'One', (8, 60000, 500): 'EightHalf'}[(g, n, nb)]
        for a, x in A.items():
            o.mac(f"Dr{tag}{a}Tf", f"{x['gf']/1000:.1f}"); o.mac(f"Dr{tag}{a}EE", f"{x['e2e']:.1f}")
        o.mac(f"Dr{tag}Chg", pm(F["chg"])); o.mac(f"Dr{tag}Reg", f"{F['reg']:.1f}"); o.mac(f"Dr{tag}Unreg", f"{F['unreg']:.1f}"); o.mac(f"Dr{tag}Gib", f"{F['gib']:.1f}")
        if "M" in A: o.mac(f"Dr{tag}MChg", pm(A["M"]["chg"])); o.mac(f"Dr{tag}MP", f"{A['M']['p']:.2f}")
    o.table("perf", rows)
    o.mac("DrChgMin", pm(min(chg))); o.mac("DrChgMax", pm(max(chg))); o.mac("DrConfigs", len(chg)); o.mac("DrFails", r["fails"]); o.mac("DrSep", "yes" if sep else "no")
    o.mac("DrRuns", sum(a["n"] for e in r["configs"] for a in e["arms"].values()))
    ok, n = checks(r, "F"); o.mac("DrCheckF", f"{ok} of {n}"); ok, n = checks(r, "S"); o.mac("DrCheckS", f"{ok} of {n}")
    o.mac("DrSuiteGpuS", ctest(r, "S")); o.mac("DrSuiteGpuF", ctest(r, "F")); o.mac("DrSuiteCpuF", cpusuite("c191"))
    name = lambda c: (c['config'].split('-')[0] if c['config'][0] == 's' else 'd' + c['config'].split('-')[0]).replace('_', chr(92) + '_')
    o.table("checks", [f"\\code{{{name(c)}}} & {c['g']} & {'head before' if c['arm'] == 'S' else 'head'} & {'pass' if c['ok'] else 'FAIL'} & {c['nreg']} & {c['gib']:.1f} & {c['reg'] + c['unreg']:.1f} & {c['wall']:.1f}\\\\" for c in sorted(r["checks"], key=lambda c: (c['config'].split('-')[0], c['g'], c['arm'] != 'S'))])
    o.close()

if __name__ == "__main__": {"fix1": fix1, "fix2": fix2, "fix3": fix3, "c191": c191}[sys.argv[1]]()
