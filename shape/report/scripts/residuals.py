#!/usr/bin/env python3
"""Compare the residual lines (lines with '||' and '=') that each DPLASMA test prints in the before and after
ctest logs (ctest's LastTest.log, which keeps the output of passing tests too).
usage: residuals.py <tag>/<logname with {v}> ..."""
import os, re, sys
T = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
def per_test(path):
    out = {}; cur = None
    for line in open(path, errors="replace"):
        st = re.match(r"\d+/\d+ Testing: (\S+)", line)
        if st: cur = st.group(1); out.setdefault(cur, []); continue
        if cur and "||" in line and "=" in line:
            out[cur].append(line.strip())
    return out
def compare(arg):
    """(tests that print residuals, residual lines, tests identical, names of tests that differ, first differing pair)"""
    fb = os.path.join(T, "logs", arg.format(v="before")); fa = os.path.join(T, "logs", arg.format(v="after"))
    if not (os.path.exists(fb) and os.path.exists(fa)): return None
    b = per_test(fb); a = per_test(fa)
    common = [t for t in b if t in a and t.startswith("dplasma_") and (b[t] or a[t])]
    diff = [t for t in common if b[t] != a[t]]
    pairs = [(t, next(((x, y) for x, y in zip(b[t], a[t]) if x != y), ("", ""))) for t in diff]
    return len(common), sum(len(b[t]) for t in common), len(common) - len(diff), diff, pairs
if __name__ == "__main__":
    for arg in sys.argv[1:]:
        n, nl, same, diff, pairs = compare(arg)
        print(f"{arg}: {n} DPLASMA tests print residuals ({nl} lines); identical in {same}, different in {len(diff)}")
        for t, (x, y) in pairs: print("  DIFF", t); print("    before:", x[:150]); print("    after: ", y[:150])
