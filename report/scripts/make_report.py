#!/usr/bin/env python3
"""Generate gen/*.tex for the PR #178 report (revision 2) from the logs in ../logs (no number is typed by hand).
Builds: base = master, head = #178 before the two commits (conversion ON by default), min = #178 with them."""
import re, csv, glob, statistics as st, collections, os, sys
T = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L = os.path.join(T, 'logs'); G = os.path.join(T, 'report', 'gen'); os.makedirs(G, exist_ok=True)
macros = {}
def sci(x, bold=False):
    if x == 0: return '0'
    if 0.1 <= x < 1000: t = ('%.2g' % x if x < 1 else '%.1f' % x) if x < 10 else '%.0f' % x
    else:
        m, e = ('%.1e' % x).split('e'); t = r'%s\,×\,10\textsuperscript{%d}' % (m, int(e)) if bold else r'$%s\times10^{%d}$' % (m, int(e))
    return r'\textbf{%s}' % t if bold else t

# ---------- CPU reproducers ----------
def parse_correct(path, builds):
    """-> d[build][case] = list of (exit, text)"""
    d = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in open(path, errors='replace'):
        m = re.match(r'(lu|view|ger) (\S+) (.*?) r=\d+ exit=(\d+) \| (.*)', line)
        if not m or m.group(2) not in builds: continue
        d[m.group(2)][(m.group(1), m.group(3))].append((int(m.group(4)), m.group(5)))
    return d
C = {}
C.update(parse_correct(L+'/correct_main.log', ('base', 'head')))
C.update(parse_correct(L+'/correct_min.log', ('min',)))
BUILDS = ['base', 'head', 'min']
# The combined reproducer stops at its first failure: for min at N=378 (getrf_1d fails),
# dlaswp and dgetrf_incpiv come from runs that skip what precedes them (correct_isolated_min.log).
ISO = collections.defaultdict(list)
for line in open(L+'/correct_isolated_min.log', errors='replace'):
    m = re.match(r'iso (\S+) (\S+) N=378 r=\d+ exit=(\d+) \| (.*)', line)
    if m: ISO[(m.group(1), m.group(2))].append((int(m.group(3)), m.group(4)))
assert len(ISO[('min', 'incpiv-only')]) == 3 and len(ISO[('min', 'laswp+incpiv')]) == 3
def cell(runs, rx):
    """one table cell: value if all runs agree and exit 0, else failure count"""
    bad = sum(1 for e, _ in runs if e != 0)
    if bad: return r'\textbf{crashes %d/%d}' % (bad, len(runs))
    vals = []
    for _, t in runs:
        m = re.search(rx, t)
        vals.append(float(m.group(1)) if m else None)
    assert None not in vals, (runs, rx)
    lo, hi = min(vals), max(vals)
    b = hi > 1e-10
    return sci(hi, b) if lo == hi else '%s--%s' % (sci(lo, b), sci(hi, b))
rows = [
 (r'\code{dgetrf\_1d}, $N{=}380$', ('lu', 'N=380'), r'GETRF_1D.*?LU rel\.diff ([0-9.e+-]+)'),
 (r'\code{dlaswp}, $N{=}380$', ('lu', 'N=380'), r'LASWP.*?rel\.diff ([0-9.e+-]+)'),
 (r'\code{dgetrf\_incpiv}, $N{=}380$', ('lu', 'N=380'), r'GETRF_INCPIV.*?LU rel\.diff ([0-9.e+-]+)'),
 None,
 (r'\code{dgetrf\_1d}, $N{=}378^\ast$', ('lu', 'N=378'), r'GETRF_1D.*?LU rel\.diff ([0-9.e+-]+)'),
 (r'\code{dlaswp}, $N{=}378^\ast$', ('lu', 'N=378'), r'LASWP.*?rel\.diff ([0-9.e+-]+)'),
 (r'\code{dgetrf\_incpiv}, $N{=}378^\ast$', ('lu', 'N=378'), r'GETRF_INCPIV.*?LU rel\.diff ([0-9.e+-]+)'),
 (r'\code{dgetrf\_1d} on a $378$ view of $380^\ast$', ('view', 'V=378'), r'VIEW GETRF_1D.*?LU rel\.diff ([0-9.e+-]+)'),
]
out = []
for row in rows:
    if row is None: out.append(r'\addlinespace'); continue
    name, key, rx = row
    cs = []
    for b in BUILDS:
        runs = C[b][key]
        if b == 'min' and key == ('lu', 'N=378') and 'LASWP' in rx: runs = ISO[(b, 'laswp+incpiv')]
        if b == 'min' and key == ('lu', 'N=378') and 'INCPIV' in rx: runs = ISO[(b, 'incpiv-only')]
        cs.append(cell(runs, rx))
    out.append(name + ' & ' + ' & '.join(cs) + r'\\')
open(G+'/tab_lu_rows.tex', 'w').write('\n'.join(out) + '\n')
# the claims of the text about min
for key in (('lu', 'N=378'), ('view', 'V=378')): assert all(e != 0 for e, _ in C['min'][key]), key
assert all(e != 0 for e, _ in ISO[('min', 'laswp+incpiv')]) and all(e == 0 for e, _ in ISO[('min', 'incpiv-only')])
# GER: wrong entries
out = []
for lab, key in ((r'$32$, $64$ ($M{=}N{=}256$)', 'M=256 N=256 MB=32 NB=64'), (r'$32$, $64$ ($M{=}N{=}250$)', 'M=250 N=250 MB=32 NB=64'),
                 (r'$64$, $64$ ($M{=}N{=}256$)', 'M=256 N=256 MB=64 NB=64'), (r'$64$, $32$ ($M{=}N{=}256$)', 'M=256 N=256 MB=64 NB=32')):
    cs = []
    for b in BUILDS:
        runs = C[b][('ger', key)]
        w = [int(re.search(r'wrong elements (\d+) of (\d+)', t).group(1)) for _, t in runs]
        tot = int(re.search(r'wrong elements (\d+) of (\d+)', runs[0][1]).group(2))
        cs.append('0' if max(w) == 0 else r'\textbf{%d--%d}' % (min(w), max(w)) if min(w) != max(w) else r'\textbf{%d}' % w[0])
    out.append(lab + ' & %d & ' % tot + ' & '.join(cs) + r'\\')
open(G+'/tab_ger_rows.tex', 'w').write('\n'.join(out) + '\n')
macros['NrunsCorrect'] = str(len(C['min'][('lu', 'N=378')]))
# Debug build: same reproducers
dbg = parse_correct(L+'/correct_min_dbg.log', ('min-dbg',))['min-dbg']
ok = sum(1 for k, v in dbg.items() for e, _ in v if e == 0); tot = sum(len(v) for v in dbg.values())
for key in (('lu', 'N=378'), ('view', 'V=378')): assert all(e != 0 for e, _ in dbg[key]), key
macros['DbgReproOK'] = str(ok); macros['DbgReproTotal'] = str(tot); macros['DbgReproFail'] = str(tot - ok)

# ---------- performance ----------
P = collections.defaultdict(list)
for r in csv.DictReader(open(L+'/perf_min.tsv'), delimiter='\t'):
    assert r['check'] == 'OK,OK,', r
    P[(r['N'], r['build'])].append((float(r['dgemm_s']), float(r['dpotrf_s']), int(r['dgemm_extra_kB'])/1024.))
out = []
K = {'base': 'Base', 'head': 'Head', 'min': 'Min'}
for N in ('8000', '8192'):
    for b, lab in (('base', 'master'), ('head', r'\#178 before (ON by default)'), ('min', r'\#178 now (OFF by default)')):
        v = P[(N, b)]; g = [x[0] for x in v]; p = [x[1] for x in v]; m = [x[2] for x in v]
        out.append(r'%s & %s & %.3f (%.3f--%.3f) & %.3f (%.3f--%.3f) & %.0f (%.0f--%.0f)\\' % (
            ('$%s$%s' % (N, r'$^\ast$' if N == '8000' else '')) if b == 'base' else '', lab, st.median(g), min(g), max(g), st.median(p), min(p), max(p), st.median(m), min(m), max(m)))
        sfx = '' if N == '8000' else 'Al'
        macros['Gemm'+K[b]+sfx] = '%.2f' % st.median(g); macros['Mem'+K[b]+sfx] = '%.0f' % st.median(m); macros['Potrf'+K[b]+sfx] = '%.3f' % st.median(p)
    if N == '8000': out.append(r'\addlinespace')
open(G+'/tab_perf_rows.tex', 'w').write('\n'.join(out) + '\n')
macros['PerfReps'] = str(len(P[('8000', 'min')]))
macros['MemHeadGiB'] = '%.1f' % (st.median([x[2] for x in P[('8000', 'head')]])/1024.)

# ---------- GPU ----------
Gp = collections.defaultdict(list)
for gl in (sorted(glob.glob(L+'/gpu2-*.log'))[-1], sorted(glob.glob(L+'/gpu4-*.log'))[-1]):
    for line in open(gl, errors='replace'):
        m = re.match(r'gpu (\S+) N=(\d+) NB=\d+ r=\d+ exit=(\d+) \| (.*)', line)
        if not m: continue
        b, N, ex, txt = m.groups()
        gm = re.search(r'GEMM.*?result rel\.diff ([0-9.e+-]+)', txt); pl = re.search(r'POTRFLOW lower-triangle rel\.diff ([0-9.e+-]+)', txt)
        Gp[(b, N)].append((int(ex), float(gm.group(1)) if gm else None, float(pl.group(1)) if pl else None))
def gcell(v, i):
    assert len(v) == 3, v
    ab = sum(1 for x in v if x[0] != 0)
    if ab and i == 2: assert ab == len(v); return 'not reached'
    if ab: return r'\textbf{aborts %d/%d}' % (ab, len(v))
    bad = sum(1 for x in v if x[i] > 1e-10)
    return r'\textbf{wrong %d/%d}' % (bad, len(v)) if bad else 'correct %d/%d' % (len(v), len(v))
out = []
for lab, i in ((r'\code{dgemm}', 1), (r'\code{dpotrf} (lower triangle)', 2)):
    for N, nb in (('1000', '96'), ('8000', '256'), ('8192', '256')):
        out.append(r'%s & $%s$, $%s$%s & ' % (lab if N == '1000' else '', N, nb, '' if N == '8192' else r'$^\ast$') +
                   ' & '.join(gcell(Gp[(b, N)], i) for b in ('base-cuda-x', 'head-cuda', 'min-cuda')) + r'\\')
    if i == 1: out.append(r'\addlinespace')
open(G+'/tab_gpu_rows.tex', 'w').write('\n'.join(out) + '\n')
macros['GpuGemmPartial'] = gcell(Gp[('min-cuda', '1000')] , 1).replace(r'\textbf{', '').replace('}', '')

# ---------- suites ----------
def ctest(path):
    s = open(path, errors='replace').read()
    m = re.search(r'(\d+)% tests passed, (\d+) tests failed out of (\d+)', s)
    return int(m.group(3)) - int(m.group(2)), int(m.group(3)), sorted(set(re.findall(r'\d+ - (\S+) \((?:Failed|Timeout|Not Run|SEGFAULT|Subprocess aborted)', s)))
for k, f in (('CtestMin', 'ctest-min.log'), ('CtestDbg', 'ctest-min-dbg.log'), ('CtestGpuMin', 'ctest-gpu-min-cuda.log'),
             ('CtestGpuMpiHead', 'ctest-gpu-mpi-head-cuda.log')):
    p, n, fl = ctest(L+'/'+f); macros[k] = '%d/%d' % (p, n); macros[k+'Failed'] = ', '.join(x.replace('_', r'\_') for x in fl) or 'none'
# #178 before: 39 passed in a one-task job, the other 20 (MPI tests) in a four-task job
one = open(L+'/ctest-gpu-head-cuda.log', errors='replace').read(); four = open(L+'/ctest-gpu-mpi-head-cuda.log', errors='replace').read()
nostart = set(re.findall(r'\d+ - (\S+) \(Failed\)', one)); passed4 = set(re.findall(r'Test +#\d+: (\S+) \.+ +Passed', four))
assert nostart and nostart <= passed4, nostart - passed4
macros['GpuHeadTotal'] = '%d/%d' % (len(re.findall(r' Passed ', one)) + len(nostart), len(re.findall(r' Passed ', one)) + len(nostart))
# leaks: measured on the head built with OFF (reused, see the revision log)
for b, k in (('base', 'Base'), ('head-off', 'HeadOff')):
    s = open(L+'/vg_lapack_%s.log' % b, errors='replace').read()
    d = re.search(r'definitely lost: ([\d,]+) bytes in ([\d,]+) blocks', s); i = re.search(r'indirectly lost: ([\d,]+) bytes in ([\d,]+) blocks', s)
    macros['Leak'+k] = '%s + %s' % (d.group(2), i.group(2))
mp = open(L+'/correct_mpi_min.log').read()
macros['MpiOK'] = '%d/%d' % (len(re.findall(r'^mpi min \S.*exit=0.*GEMM.*-> OK\|POTRF.*-> OK', mp, re.M)), len(re.findall(r'^mpi min \S', mp, re.M)))
open(G+'/numbers_auto.tex', 'w').write(''.join(r'\newcommand{\%s}{%s}' % kv + '\n' for kv in sorted(macros.items())))
for kv in sorted(macros.items()): print('%-16s %s' % kv)
