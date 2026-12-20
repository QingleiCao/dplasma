#!/usr/bin/env python3
"""Locate the dependencies of a JDF file and their properties.

A JDF is scanned once, skipping comments, strings, inline C (%{ ... %}) and the
bodies of the task classes. Every dependency (text after '<-' or '->' up to the
next dependency, flow, priority line or BODY) is returned with its direction,
its targets and its property block, if any.
"""
import re
import sys
from collections import namedtuple

Dep = namedtuple("Dep", "file line direction flowacc flow text props pstart pend guard targets task")

DEPRECATED = ("type", "type_remote", "type_data",
              "layout", "layout_remote", "layout_data",
              "count", "count_remote", "count_data",
              "displ", "displ_remote", "displ_data")


def mask(src):
    """Return src with comments, strings, inline C and bodies blanked (same length)."""
    out = list(src)
    n = len(src)
    i = 0
    inline = []   # (start, end) of %{ ... %} blocks
    def blank(a, b):
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "
    in_body = False
    while i < n:
        c = src[i]
        two = src[i:i+2]
        if two == "/*":
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            blank(i, j); i = j; continue
        if two == "//":
            j = src.find("\n", i)
            j = n if j < 0 else j
            blank(i, j); i = j; continue
        if two == "%{":
            j = src.find("%}", i + 2)
            j = n if j < 0 else j + 2
            inline.append((i, j))
            # keep the delimiters, blank the code with a filler that is not punctuation
            for k in range(i + 2, j - 2):
                if out[k] != "\n":
                    out[k] = "@"
            i = j; continue
        if c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            j = min(n, j + 1)
            for k in range(i + 1, j - 1):
                if out[k] != "\n":
                    out[k] = "@"
            i = j; continue
        i += 1
    masked = "".join(out)
    # blank the bodies: from a line starting with BODY to the line END
    res = list(masked)
    for m in re.finditer(r"(?m)^[ \t]*BODY\b", masked):
        e = re.compile(r"(?m)^[ \t]*END\b").search(masked, m.end())
        if e is None:
            continue
        # keep the BODY keyword and its property block, blank the braces part
        b = masked.find("{", m.end())
        if b < 0 or b > e.start():
            continue
        for k in range(b, e.start()):
            if res[k] != "\n":
                res[k] = " "
    return "".join(res)


ARROW = re.compile(r"(?<![A-Za-z0-9_)\]])(?:<-|->)")
FLOWSTART = re.compile(r"(?m)^[ \t]*(RW|READ|WRITE|CTL)[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*(?=<-|->)")
TASKHDR = re.compile(r"(?m)^([A-Za-z_][A-Za-z0-9_]*)[ \t]*\(([^)]*)\)")


def find_matching(masked, i):
    """masked[i] == '['; return the index after the matching ']' (inline C is opaque)."""
    depth = 0
    n = len(masked)
    while i < n:
        if masked.startswith("%{", i):
            j = masked.find("%}", i)
            i = j + 2
            continue
        if masked[i] == "[":
            depth += 1
        elif masked[i] == "]":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("unbalanced [")


def parse_props(src, masked, a, b):
    """Properties of the block src[a:b] ('[' ... ']'): ordered list of (name, value)."""
    props = []
    i = a + 1
    end = b - 1
    while i < end:
        m = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*").match(masked, i, end)
        if not m:
            if masked[i:end].strip() == "":
                break
            raise ValueError("cannot parse properties: %r" % src[a:b])
        name = m.group(1)
        j = m.end()
        if masked.startswith("%{", j):
            k = masked.find("%}", j) + 2
        elif masked[j] == '"':
            k = masked.find('"', j + 1) + 1
        else:
            mm = re.compile(r"[^\s\]]+").match(masked, j, end)
            k = mm.end()
        props.append((name, src[j:k]))
        i = k
    return props


def deps_of(path):
    src = open(path).read()
    masked = mask(src)
    deps = []
    # boundaries of the dependency text
    arrows = [m for m in ARROW.finditer(masked)]
    flows = [(m.start(), m.group(1), m.group(2)) for m in FLOWSTART.finditer(masked)]
    tasks = [(m.start(), m.group(1)) for m in TASKHDR.finditer(masked)]
    stops = re.compile(r"(?m)^[ \t]*(?:;|BODY\b|RW\b|READ\b|WRITE\b|CTL\b|END\b|:)")
    for idx, m in enumerate(arrows):
        s = m.end()
        nxt = arrows[idx + 1].start() if idx + 1 < len(arrows) else len(masked)
        st = stops.search(masked, s)
        e = min(nxt, st.start() if st else len(masked))
        text_m = masked[s:e]
        # a property block, if any, is the last [...] of the dependency text
        pstart = pend = -1
        props = []
        ldef = None
        k = masked.find("[", s, e)
        while k >= 0:
            kend = find_matching(masked, k)
            inner = masked[k + 1:kend - 1]
            if masked[kend:e].strip() != "":
                # definitions local to the dependency: -> (c) ? [i = 0 .. n] A f(i)
                ldef = (k, kend)
            elif re.match(r"\s*[A-Za-z_][A-Za-z0-9_.]*\s*=", inner):
                pstart, pend = k, kend
                props = parse_props(src, masked, k, kend)
                break
            k = masked.find("[", kend, e)
        body = masked[s:pstart if pstart >= 0 else e]
        if ldef:
            body = body[:ldef[0] - s] + " " * (ldef[1] - ldef[0]) + body[ldef[1] - s:]
        # guard and targets
        guard = "none"
        calls = body
        q = body.find("?")
        if q >= 0:
            guard = "ternary" if ":" in body[q:] else "binary"
            calls = body[q + 1:]
        parts = [p.strip() for p in calls.split(":")] if guard == "ternary" else [calls.strip()]
        targets = []
        for p in parts:
            p = re.sub(r"\s+", " ", p)
            if re.match(r"^(NEW|NULL)\b", p):
                targets.append(p.split()[0])
            elif re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", p):
                targets.append("task")
            elif re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*\(", p):
                targets.append("data")
            else:
                targets.append("?" + p[:30])
        fl = [f for f in flows if f[0] < m.start()]
        tk = [t for t in tasks if t[0] < m.start()]
        deps.append(Dep(path, src.count("\n", 0, m.start()) + 1,
                        "in" if m.group(0) == "<-" else "out",
                        fl[-1][1] if fl else "?", fl[-1][2] if fl else "?",
                        src[s:e], props, pstart, pend, guard, tuple(targets),
                        tk[-1][1] if tk else "?"))
    return src, deps


if __name__ == "__main__":
    from collections import Counter
    cnt = Counter()
    kw = Counter()
    ndeps = 0
    for path in sys.argv[1:]:
        src, deps = deps_of(path)
        for d in deps:
            names = tuple(sorted(n for n, _ in d.props if n in DEPRECATED))
            others = tuple(sorted(n for n, _ in d.props if n not in DEPRECATED))
            if not names:
                continue
            ndeps += 1
            for n in names:
                kw[n] += 1
            cnt[(d.direction, d.flowacc, d.guard, d.targets, names, others)] += 1
    print("dependencies with deprecated keywords:", ndeps)
    print("keyword uses:", dict(kw))
    for k, v in sorted(cnt.items(), key=lambda kv: (-kv[1], str(kv[0]))):
        print("%5d  %s" % (v, k))
