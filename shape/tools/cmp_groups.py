#!/usr/bin/env python3
"""Compare how two builds group the dependencies of each flow by datatype.

    cmp_groups.py <before>/src <after>/src

For every generated <jdf>.c of both build trees, read each flow (parsec_flow_t)
with its input and output dependencies (parsec_dep_t: dep_index,
dep_datatype_index) and check, flow by flow and direction by direction, that
the same dependencies share a datatype index. Dependencies are matched by their
order in the JDF (the line number in their name), which the conversion keeps.
"""
import glob, os, re, sys

DEP = re.compile(r"static const parsec_dep_t (flow_of_\w+_dep\d+_atline_(\d+)(?:_if(?:true|false))?) = \{(.*?)\n\};", re.S)
FLOW = re.compile(r'static const parsec_flow_t (flow_of_\w+) = \{(.*?)\n\};', re.S)

def load(path):
    src = open(path).read()
    deps = {}
    for m in DEP.finditer(src):
        g = lambda k: int(re.search(r'\.' + k + r' = ([^,\n]+)', m.group(3)).group(1))
        deps[m.group(1)] = (int(m.group(2)), g('dep_index'), g('dep_datatype_index'))
    flows = {}
    for m in FLOW.finditer(src):
        for way in ('dep_in', 'dep_out'):
            mm = re.search(r'\.' + way + r'\s*= \{(.*?)\}', m.group(2), re.S)
            if not mm:
                continue
            names = re.findall(r'&(\w+)', mm.group(1))
            if names:
                flows[(m.group(1), way)] = sorted(deps[n] for n in names)   # by line
    return flows

def partition(deps):
    seen = {}
    return tuple(seen.setdefault(d[2], len(seen)) for d in deps)

a_dir, b_dir = sys.argv[1], sys.argv[2]
files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(b_dir, '*.c'))
               if (os.path.exists(p[:-2] + '.jdf') or os.path.basename(p) == 'map2.c') and os.path.exists(os.path.join(a_dir, os.path.basename(p))))
nflow = ndeps = npart = norder = ngroups_a = ngroups_b = 0
bad = []
for f in files:
    A = load(os.path.join(a_dir, f)); B = load(os.path.join(b_dir, f))
    if set(A) != set(B):
        bad.append((f, 'flows differ', sorted(set(A) ^ set(B))[:4])); continue
    for k in sorted(A):
        a, b = A[k], B[k]
        nflow += 1; ndeps += len(a)
        ngroups_a += len(set(x[2] for x in a)); ngroups_b += len(set(x[2] for x in b))
        if len(a) != len(b) or partition(a) != partition(b):
            npart += 1; bad.append((f, k, [x[2] for x in a], [x[2] for x in b]))
        elif [x[1] for x in a] != [x[1] for x in b]:
            norder += 1
print("files %d  flows x directions %d  dependencies %d  datatype groups %d -> %d  partition changed %d  only the order changed %d"
      % (len(files), nflow, ndeps, ngroups_a, ngroups_b, npart, norder))
for x in bad[:60]:
    print("  ", x)
