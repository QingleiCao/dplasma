#!/usr/bin/env python3
"""Rewrite the deprecated dependency properties of JDF files as shapes.

    to_shape.py [--check] file.jdf ...

Every dependency that uses type / type_remote / type_data gets one
[ shape = %{ ... %} ] that fills the same description:

  class  dependency                      keywords             shape sets
  A      input from a task               type_remote=R        data: adt(R)
  B      input from a data collection    type=T type_data=D   data: adt(D)             task: adt(T)
  C      output to a data collection     type=T type_data=D   task: datatype(T)        data: datatype(D)
  D      output to a task                type_remote=R        task: arena(DEFAULT)     data: adt(R)
  E      input from NEW                  type=T               task: adt(T)
  F      output to a task                type=T type_remote=R task: adt(T)             data: adt(R)
  G      output to a task                type=T               task: adt(T)             data: arena(DEFAULT)

A shape is written on one line with single spaces: ptgpp compares the text of
two shapes, white space included, to decide whether their dependencies share a
datatype index (one payload on the wire). Any other combination of keywords
stops the script. --check only reports the classes.
"""
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jdfdeps  # noqa: E402

RET = re.compile(r"^%\{\s*return\s+(.*?)\s*;\s*%\}$", re.S)
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def adt(value, base):
    """The C expression of the arena datatype a keyword value names."""
    m = RET.match(value)
    if m:
        if "\n" in m.group(1):
            raise ValueError("multi-line value %r" % value)
        return m.group(1)
    if NAME.match(value):
        return "PARSEC_%s_%s_ADT" % (base, value)
    raise ValueError("unsupported value %r" % value)


def classify(d):
    names = tuple(sorted(n for n, _ in d.props if n in jdfdeps.DEPRECATED))
    if not names:
        return None
    if any(n not in jdfdeps.DEPRECATED for n, _ in d.props):
        raise ValueError("%s:%d: other properties next to the deprecated ones" % (d.file, d.line))
    t = set(d.targets)
    if d.direction == "in":
        if "task" in t and t <= {"task", "NULL"} and names == ("type_remote",):
            return "A"
        if t == {"data"} and names == ("type", "type_data"):
            return "B"
        if t == {"NEW"} and names == ("type",):
            return "E"
    else:
        if t == {"data"} and names == ("type", "type_data"):
            return "C"
        if t == {"task"}:
            if names == ("type_remote",):
                return "D"
            if names == ("type", "type_remote"):
                return "F"
            if names == ("type",):
                return "G"
    raise ValueError("%s:%d: no rule for %s %s %s" % (d.file, d.line, d.direction, d.targets, names))


def statements(cls, d, base):
    v = {n: adt(val, base) for n, val in d.props}
    default_arena = "PARSEC_%s_DEFAULT_ADT->arena" % base
    if cls == "A":
        return ["parsec_dep_type_set_adt(&spec->data, %s);" % v["type_remote"]]
    if cls == "B":
        return ["parsec_dep_type_set_adt(&spec->data, %s);" % v["type_data"],
                "parsec_dep_type_set_adt(&spec->task, %s);" % v["type"]]
    if cls == "C":
        return ["parsec_dep_type_set_datatype(&spec->task, %s->opaque_dtt);" % v["type"],
                "parsec_dep_type_set_datatype(&spec->data, %s->opaque_dtt);" % v["type_data"]]
    if cls == "D":
        return ["parsec_dep_type_set_arena(&spec->task, %s);" % default_arena,
                "parsec_dep_type_set_adt(&spec->data, %s);" % v["type_remote"]]
    if cls == "E":
        return ["parsec_dep_type_set_adt(&spec->task, %s);" % v["type"]]
    if cls == "F":
        return ["parsec_dep_type_set_adt(&spec->task, %s);" % v["type"],
                "parsec_dep_type_set_adt(&spec->data, %s);" % v["type_remote"]]
    if cls == "G":
        return ["parsec_dep_type_set_adt(&spec->task, %s);" % v["type"],
                "parsec_dep_type_set_arena(&spec->data, %s);" % default_arena]
    raise AssertionError(cls)


def convert(path, check=False):
    src, deps = jdfdeps.deps_of(path)
    base = os.path.basename(path)[:-len(".jdf")]
    classes = Counter()
    out = src
    for d in sorted(deps, key=lambda d: -d.pstart):
        cls = classify(d)
        if cls is None:
            continue
        classes[cls] += 1
        if check:
            continue
        # One line, single spaces: ptgpp compares the text of two shapes to decide
        # whether their dependencies share a datatype, white space included.
        st = statements(cls, d, base)
        out = out[:d.pstart] + "[ shape = %{ " + " ".join(st) + " %} ]" + out[d.pend:]
    if not check and out != src:
        open(path, "w").write(out)
    return classes


if __name__ == "__main__":
    args = sys.argv[1:]
    check = "--check" in args
    files = [a for a in args if a != "--check"]
    total = Counter()
    for f in files:
        c = convert(f, check)
        total.update(c)
    print("files: %d   dependencies: %d   %s" % (len(files), sum(total.values()),
                                                 "  ".join("%s=%d" % kv for kv in sorted(total.items()))))
