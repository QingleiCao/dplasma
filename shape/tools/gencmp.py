#!/usr/bin/env python3
"""Compare the C code that parsec-ptgpp generates from the JDF files before (keywords) and after (shapes).

usage: gencmp.py <before build>/src <after build>/src [-v] [file.c ...]

For every generated file present in both directories, the two texts are brought to one form and compared:

 1. The inline functions that hold the value of a keyword (before: they return a parsec_arena_datatype_t*)
    and the ones that hold a shape (after: they fill a parsec_dep_spec_t) are taken out of the text and kept.
 2. Every place that fills a description of a dependency ("parsec_dep_spec_t __parsec_dep_spec = ...", up to
    the end of its block) is replaced by what that place does with it: the calls that read the description,
    and, for each field these calls read, the expression the field holds (or "unset").
      before:  __parsec_dep_spec.data.arena = f(args)->arena;          with f: return E;
      after:   f(args, &__parsec_dep_spec);  with f: parsec_dep_type_set_adt(&spec->data, E);
      both ->  data.arena = E @(args) ->arena
    A field that is set but that no call of the block reads is counted and left out (class "set, not read").
 3. Names that carry a line number of the JDF or the rank of an expression are made the same.

What is still different after that is sorted into the classes this script knows, each counted:
   receive      the receive of an input from a task: before parsec_dep_wire_apply(.., NONE) (count 1), after
                parsec_dep_wire_receive (count = bytes that arrive / size of the datatype); arena and datatype equal
   predecessors a difference inside iterate_predecessors_of_*, which PaRSEC calls only to count dependencies
                (parsec.c) and to print links (PINS iterators_checker); neither reads the description
   locals       a shape is evaluated with the copy of the locals of the task that iterate_successors/_predecessors
                make (__jdf2c__tmp_locals), a keyword with the locals themselves: the same values
   order        a function whose lines are the same in another order (output dependencies reordered)
   auto-check   the checks "the shape ... receives the data with AUTO" that only code with a shape has
   lookup       in datatype_lookup_of_* (what a task receives), (a) the entry of an input that is read from a data
                collection or is NEW: no task sends it, so nothing is received with it. Before it held the DEFAULT
                arena and datatype, after it holds the data side of the shape; (b) the entries of the outputs, which
                no caller of get_datatype() asks for (remote_dep_comm.c, parsec_reshape.c, device_gpu.c all set
                0x80000000 in the mask: an input)
and anything else is printed as "UNEXPLAINED" with the two texts. Exit status 1 if any is left.
"""
import os, re, sys, difflib, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jdfdeps

FIELDS = ("arena", "datatype", "count", "displ")

def split_args(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([": depth += 1
        elif ch in ")]": depth -= 1
        if ch == "," and depth == 0: out.append(cur.strip()); cur = ""
        else: cur += ch
    if cur.strip(): out.append(cur.strip())
    return out

def match_paren(s, i):
    """index just after the parenthesis that closes the one at s[i]"""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "(": depth += 1
        elif s[j] == ")":
            depth -= 1
            if depth == 0: return j + 1
    raise ValueError("unbalanced")

DEF = re.compile(r"^static inline (const parsec_arena_datatype_t\*|void) (\w+_inline_c_expr\d+_line_\d+)\(([^\n]*)\)\n\{\n(.*?)^\}\n", re.S | re.M)
SETTER = re.compile(r"parsec_dep_type_set_(adt|arena|datatype|count|displ)\(")

def take_inline(text):
    """-> text without the keyword/shape functions, {name: ('expr', E) or ('shape', [(setter, side, E)])}"""
    funcs = {}
    def repl(m):
        ret, name, params, body = m.groups()
        if ret == "void" and "parsec_dep_spec_t *spec" not in params: return m.group(0)
        lines = [l for l in body.split("\n") if l.strip() and not l.lstrip().startswith("#line")]
        if ret != "void":
            r = [l for l in lines if l.strip().startswith("return ")]
            assert len(r) == 1, (name, r)
            e = r[0].strip()[len("return "):].rstrip().rstrip(";").strip()
            funcs[name] = ("expr", e)
        else:
            code = " ".join(l for l in lines if "parsec_dep_type_set_" in l)
            sets, i = [], 0
            while True:
                mm = SETTER.search(code, i)
                if not mm: break
                j = match_paren(code, mm.end() - 1)
                a = split_args(code[mm.end():j - 1])
                side = re.fullmatch(r"&spec->(data|task)", a[0]).group(1)
                sets.append((mm.group(1), side, a[1])); i = j
            rest = SETTER.sub("", code)
            assert sets, (name, body[-300:])
            funcs[name] = ("shape", sets)
        assert "dep_ctx" not in str(funcs[name][1]), name     # the value does not depend on what comes in
        return ""
    return DEF.sub(repl, text), funcs

BARE = re.compile(r"PARSEC_\w+_ADT")
def canon(expr, member, ctx):
    """E, 'arena' -> 'E @(ctx) ->arena'; a named arena datatype of the taskpool has no context"""
    e = expr.strip()
    if member is None:
        mm = re.fullmatch(r"(.*)->(arena|opaque_dtt)", e, re.S)
        if mm: e, member = mm.group(1).strip(), mm.group(2)
    if BARE.fullmatch(e): return f"{e}->{member}" if member else e
    return f"{e} @({ctx})" + (f" ->{member}" if member else "")

CALL = re.compile(r"(\w+_inline_c_expr\d+_line_\d+)\(")
ASSIGN = re.compile(r"__parsec_dep_spec\.(data|task)\.(arena|datatype|count|displ|set) = (.*);(\s*/\*.*\*/)?$")

def statements(block):
    """split the text of a block in statements: ';' at depth 0, and 'if( .. ) { .. }' kept whole"""
    out, cur, par, brace = [], "", 0, 0
    for ch in block:
        cur += ch
        if ch == "(": par += 1
        elif ch == ")": par -= 1
        elif ch == "{": brace += 1
        elif ch == "}":
            brace -= 1
            if brace == 0 and par == 0: out.append(" ".join(cur.split())); cur = ""
        elif ch == ";" and par == 0 and brace == 0: out.append(" ".join(cur.split())); cur = ""
    if cur.strip(): out.append(" ".join(cur.split()))
    return out

class Stats(dict):
    def __missing__(self, k): return 0

def reads(stmt):
    """fields of the description a statement reads -> set of (side, field)"""
    r = set()
    if stmt.startswith("parsec_dep_type_apply("):
        a = split_args(stmt[len("parsec_dep_type_apply("):stmt.rindex(")")])
        f = re.fullmatch(r"&__parsec_dep_spec\.(data|task)", a[1]).group(1); t = re.fullmatch(r"&__parsec_dep_spec\.(data|task)", a[4]).group(1)
        r |= {(f, x) for x in ("datatype", "count", "displ")} | {(t, x) for x in FIELDS}
    elif stmt.startswith("parsec_dep_wire_apply(") or stmt.startswith("parsec_dep_wire_receive("):
        a = split_args(stmt[stmt.index("(") + 1:stmt.rindex(")")])
        s = re.fullmatch(r"&__parsec_dep_spec\.(data|task)", a[1]).group(1)
        r |= {(s, x) for x in FIELDS}
    else:
        for side, fld in re.findall(r"__parsec_dep_spec\.(data|task)\.(arena|datatype|count|displ)", stmt): r.add((side, fld))
        if re.search(r"__parsec_dep_spec\.(data|task)\.set", stmt) and not r: raise ValueError(stmt)
    return r

def spec_block(body, funcs, which, st, fname):
    """body: the text between the declaration of the description and the end of its block"""
    val = {}; out = []; inpred = fname.startswith("iterate_predecessors_of_")
    setmask = {}
    for s in statements(body):
        s = re.sub(r"^(/\*.*?\*/\s*)+", "", s)
        m = ASSIGN.match(s)
        if m:
            side, fld, e = m.group(1), m.group(2), m.group(3).strip()
            if fld == "set": setmask[side] = e; continue
            c = CALL.search(e)
            if c:
                j = match_paren(e, c.end() - 1); a = split_args(e[c.end():j - 1]); kind, ex = funcs[c.group(1)]
                assert kind == "expr" and e[:c.start()] == "", e
                mem = re.fullmatch(r"->(arena|opaque_dtt)", e[j:]).group(1)
                val[side, fld] = canon(ex, mem, ", ".join(a[:3]))
            else:
                val[side, fld] = canon(e, None, "") if not BARE.search(e) else e
            continue
        c = CALL.match(s)
        if c and s.endswith("&__parsec_dep_spec);"):
            a = split_args(s[c.end():s.rindex(")")]); kind, sets = funcs[c.group(1)]
            assert kind == "shape", s
            ctx = ", ".join(a[:3])
            if "&__jdf2c__tmp_locals" in ctx:
                # a copy of this_task->locals made at the top of the function, in which the generated code only writes
                # the slots of definitions local to a dependency (ldef[]), which no keyword or shape of DPLASMA reads
                ctx = ctx.replace("&__jdf2c__tmp_locals", "&this_task->locals"); st["locals read from the copy of the function"] += 1
            for setter, side, e in sets:
                if setter == "adt":
                    val[side, "arena"] = canon(e, "arena", ctx); val[side, "datatype"] = canon(e, "opaque_dtt", ctx)
                else:
                    val[side, setter] = canon(e, None, ctx)
            continue
        if s.startswith("if( PARSEC_UNLIKELY(") and "PARSEC_ARENA_AUTO ==" in s and "parsec_fatal(" in s:
            st["auto-check"] += 1; continue
        out.append(s)
    # the masks the code before writes must name the fields it assigned
    for side, mask in setmask.items():
        want = {f for (s_, f) in val if s_ == side}
        got = {x.replace("PARSEC_DEP_TYPE_", "").lower() for x in mask.split("|") if x.strip() != "0"}
        got = {x.strip() for x in got}
        assert got == want, (which, fname, side, mask, want)
    rd = set(); meta = {"line": None, "new": False}
    NEWC = "chunk = parsec_arena_get_new_flow_copy(__parsec_dep_spec.task.arena,"
    if any(x.startswith(NEWC) for x in out):
        # the allocation of a NEW input: after, it reads the task side of the shape (and refuses a shape without arena)
        assert len(out) == 2 and out[0].startswith("if( NULL == __parsec_dep_spec.task.arena )") and ("task", "arena") in val, out
        a = split_args(out[1][out[1].index("(") + 1:out[1].rindex(")")])
        st["new: allocations of a NEW input"] += 1
        meta["new"] = True
        return Block([f"chunk = parsec_arena_get_new_flow_copy({val['task', 'arena']}, {val.get(('task', 'count'), '1')}, {a[2]}, {val.get(('task', 'datatype'), 'PARSEC_DATATYPE_NULL')}, {a[4]}, {a[5]});"], meta)
    for i, s_ in enumerate(out):
        rd |= reads(s_)
        if s_.startswith("parsec_dep_wire_receive("):
            # what the shape does not set is the DEFAULT arena datatype of the taskpool (parsec_dep_wire_receive)
            a = split_args(s_[s_.index("(") + 1:s_.rindex(")")]); side = re.fullmatch(r"&__parsec_dep_spec\.(data|task)", a[1]).group(1)
            val.setdefault((side, "arena"), a[2] + "->arena"); val.setdefault((side, "datatype"), a[2] + "->opaque_dtt")
            meta["line"] = int(re.search(r", line (\d+):", s_).group(1))
            out[i] = f"parsec_dep_wire_receive({a[0]}, {a[1]}, {a[2]}, {a[3]}, what);"
    for k in val:
        if k not in rd: st[f"set, not read: {k[0]}.{k[1]}"] += 1
    lines = [f"SPEC {side}.{fld} = {val.get((side, fld), 'unset')}" for side, fld in sorted(rd)]
    return Block(lines + out, meta)

class Block:
    def __init__(self, lines, meta): self.lines = lines; self.meta = meta

def subst_calls(line, funcs):
    """before, outside a description: f(args)->arena with f: return E;  ->  E @(args) ->arena"""
    i = 0
    while True:
        c = CALL.search(line, i)
        if not c: return line
        if c.group(1) not in funcs or funcs[c.group(1)][0] != "expr": i = c.end(); continue
        j = match_paren(line, c.end() - 1); mm = re.match(r"->(arena|opaque_dtt)", line[j:])
        a = split_args(line[c.end():j - 1])
        new = canon(funcs[c.group(1)][1], mm.group(1), ", ".join(a[:3]))
        line = line[:c.start()] + new + line[j + mm.end():]; i = c.start() + len(new)

DECL = "parsec_dep_spec_t __parsec_dep_spec = { .data = { .set = 0 }, .task = { .set = 0 } };"
FUNC = re.compile(r"^(?:static\s+)?(?:[\w\*]+\s+)*?(\w+)\s*\([^;{]*\)\s*\{", re.M)

def normalize(text, which, st):
    text, funcs = take_inline(text)
    text = re.sub(r"^ \* @generated .*\n", "", text, flags=re.M)
    text = re.sub(r"(parsec_arena_get_new_flow_copy\([^;]*?),[ \t]*\n[ \t]*", r"\1, ", text)
    # functions: name -> list of lines; a function is found by its header at column 0, its end by '}' at column 0
    out = collections.OrderedDict(); name = "<top>"; cur = []; section = "in"
    lines = text.split("\n"); i = 0
    hdr = re.compile(r"^(?:static |const |inline |extern )*[\w\*]+[ \*]+(\w+)\s*\($|^(\w+)\s*\(.*$")
    prev = ""
    while i < len(lines):
        l = lines[i]
        if l and not l[0].isspace() and not l.startswith(("#", "/", "}", "{", "*")) and "(" in l and not l.rstrip().endswith(";"):
            mm = re.search(r"(\w+)\s*\(", l)
            if mm and mm.group(1) not in ("if", "while", "for", "switch", "sizeof", "defined", "__attribute__"):
                out.setdefault(name, []).extend(cur); cur = []; name = mm.group(1); section = "in"
        if "these are the output dependencies remote datatypes" in l: section = "out"
        if DECL in l:
            # the block of the description ends at the '}' that closes the '{' it sits in
            depth = 0; j = i + 1; body = []
            while True:
                t = lines[j]; d = t.count("{") - t.count("}")
                if depth + d < 0: break
                depth += d; body.append(t); j += 1
            blk = spec_block("\n".join(body), funcs, which, st, name); blk.meta["section"] = section
            if blk.meta["new"]:      # written as the one statement the code before has, without the block around it
                assert cur[-1].strip() == "{" and lines[j].strip() == "}", (cur[-1], lines[j])
                cur.pop(); cur.extend(blk.lines); i = j + 1; continue
            cur.append(blk); i = j; continue
        cur.append(subst_calls(l, funcs) if which == "before" else l); i += 1
    out.setdefault(name, []).extend(cur)
    def idn(s):
        s = re.sub(r"expr\d+_line_\d+", "exprN_line_N", s); s = re.sub(r"_atline_\d+", "_atline_N", s); s = re.sub(r"dep\d+_atline", "depN_atline", s)
        s = re.sub(r"line \d+", "line N", s); s = re.sub(r"^#line \d+", "#line N", s); s = re.sub(r"dependency \d+", "dependency N", s)
        s = re.sub(r"dependency \[\d+\]", "dependency [N]", s)
        return " ".join(s.split())
    res = collections.OrderedDict()
    for k, v in out.items():
        r = res.setdefault(idn(k), [])
        for l in v:
            if isinstance(l, Block): l.lines = [idn(x) for x in l.lines]; r.append(l)
            elif idn(l): r.append(idn(l))
    return res

def flat(items):
    out = []
    for x in items:
        if isinstance(x, Block): out.append("SPECBLOCK"); out.extend(x.lines)
        else: out.append(x)
    return out

RECV_B = "parsec_dep_wire_apply(&data->wire, &__parsec_dep_spec.data, PARSEC_DEP_DEFAULT_NONE, NULL);"
RECV_A = re.compile(r"parsec_dep_wire_receive\(&data->wire, &__parsec_dep_spec\.data, PARSEC_\w+_DEFAULT_ADT, &__parsec_dep_ctx, what\);")
def is_recv_pair(b, a):
    return b == RECV_B and RECV_A.fullmatch(a) is not None

def jdf_of(cfile):
    """the JDF a generated file comes from: next to it (generated per precision), or in the source tree of the build
    (<T>/cuda-after*/src/x.c -> <T>/src-after/src/x.jdf)"""
    j = cfile[:-2] + ".jdf"
    if os.path.exists(j): return j
    d = os.path.dirname(os.path.dirname(os.path.abspath(cfile))); m = re.match(r"(?:cuda|cpu)-(before|after|cov)|(?:cpu|gpu)-(cov)", os.path.basename(d))
    j = os.path.join(os.path.dirname(d), "src-" + (m.group(1) or m.group(2)), "src", os.path.basename(cfile)[:-2] + ".jdf") if m else ""
    return j if os.path.exists(j) else None

def compare(fb, fa, st, verbose):
    b = normalize(open(fb, errors="replace").read(), "before", st); a = normalize(open(fa, errors="replace").read(), "after", st)
    deps = {d.line: d for d in jdfdeps.deps_of(jdf_of(fa))[1]}
    # the constant tables that describe the flows and their dependencies (parsec_flow_t, parsec_dep_t, the functions of
    # their conditions) follow each other in the file: compared as one piece, since a dependency that moves takes its own along
    def tables(d):
        res = collections.OrderedDict(); t = []
        for k, v in d.items():
            if k.startswith(("expr_of_cond_for_flow_of_", "flow_of_")): t.extend(v)
            else: res[k] = v
        res["<tables of the flows>"] = t
        return res
    b, a = tables(b), tables(a)
    bad = []
    for fn in list(b.keys()) + [k for k in a if k not in b]:
        ib, ia = b.get(fn, []), a.get(fn, [])
        if fn.startswith("datatype_lookup_of_"):
            bb = [x for x in ib if isinstance(x, Block)]; ab = [x for x in ia if isinstance(x, Block)]
            # the entries of the outputs: every caller of get_datatype() asks for an input (flow_mask | 0x80000000).
            # They are grouped by equal consecutive datatypes, so their number may change with the order: left out whole.
            def cut(items, key):
                i0 = next((i for i, x in enumerate(items) if isinstance(x, str) and "these are the output dependencies remote datatypes" in x), None)
                i1 = next((i for i, x in enumerate(items) if isinstance(x, str) and x.startswith("no_mask_match:")), None)
                if i0 is None: return items
                if i1 is None: i1 = len(items)     # a task class with control flows only has no such label
                assert i1 > i0, (fa, fn, key, i0, i1)
                st[key] += sum(1 for x in items[i0:i1] if isinstance(x, Block))
                return items[:i0] + ["(entries of the outputs)"] + items[i1:]
            ib = cut(ib, "lookup: entries of outputs, which no caller asks for (before)"); ia = cut(ia, "lookup: entries of outputs, which no caller asks for (after)")
            bb = [x for x in ib if isinstance(x, Block)]; ab = [x for x in ia if isinstance(x, Block)]
            if len(bb) == len(ab):
                for x, y in zip(bb, ab):
                    d = deps.get(y.meta["line"]) if y.meta["line"] else None
                    if d is not None and d.direction == "in" and "task" not in d.targets:
                        st["lookup: entries of inputs that no task sends"] += 1
                        if [l for l in x.lines if l.startswith("SPEC")] != [l for l in y.lines if l.startswith("SPEC")]: st["lookup: of these, DEFAULT before and the data side of the shape after"] += 1
                        x.lines = y.lines = ["(entry of an input that no task sends)"]
                    elif d is None and y.meta["line"]: raise ValueError((fa, fn, y.meta))
        lb, la = flat(ib), flat(ia)
        if lb == la: st["functions equal"] += 1; continue
        # explain the differences of this function
        la2 = list(la)
        if fn.startswith("iterate_predecessors_of_"):
            st["predecessors: functions that differ"] += 1; continue
        sm = difflib.SequenceMatcher(None, lb, la2, autojunk=False); rest = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal": continue
            x, y = lb[i1:i2], la2[j1:j2]
            if len(x) == len(y) and all(is_recv_pair(p, q) for p, q in zip(x, y)): st["receive"] += len(x); continue
            rest.append((x, y))
        if not rest: st["functions equal but for the receive"] += 1; continue
        # the same lines in another order (receive lines made the same first)?
        def key(l): return RECV_B if RECV_A.fullmatch(l) else l
        nrecv = sum(1 for l in la2 if RECV_A.fullmatch(l))
        if sorted(lb) == sorted(key(l) for l in la2):
            st["order: functions with the same lines in another order"] += 1; st["receive"] += nrecv; continue
        # the same again once the numbers of the dependencies are made the same: an output dependency that moved
        # in its flow has another dep_index (and bit in the masks), and its datatype index is numbered after it
        def renum(l):
            l = re.sub(r"action_mask & 0x[0-9a-f]+", "action_mask & 0xM", l)
            l = re.sub(r"\(\*flow_mask\) & 0x[0-9a-f]+U", "(*flow_mask) & 0xMU", l); l = re.sub(r"\(\*flow_mask\) &= ~0x[0-9a-f]+U", "(*flow_mask) &= ~0xMU", l)
            l = re.sub(r"\.dep_index = \d+", ".dep_index = N", l); l = re.sub(r"\.dep_datatype_index = \d+", ".dep_datatype_index = N", l)
            l = re.sub(r"\.flow_datatype_mask = (0x[0-9a-f]+)", lambda m: ".flow_datatype_mask = <%d bits>" % bin(int(m.group(1), 16)).count("1"), l)
            l = re.sub(r"output\[(\d+)\]", "output[N]", l)
            return l
        if sorted(renum(l) for l in lb) == sorted(renum(key(l)) for l in la2):
            st["order: functions with the same lines in another order, once dependencies are renumbered"] += 1; st["receive"] += nrecv
            st.setdefault("_renumbered", set()).add((os.path.basename(fa), fn)); continue
        if fn.endswith("_internal_constructor"):
            arena = lambda l: re.sub(r"(/\* PARSEC_\w+_ARENA) -> \d+ \*/", r"\1 -> N */", l)
            if sorted(arena(l) for l in lb) == sorted(arena(l) for l in la2):
                st["arenas: taskpools whose named arena datatypes are numbered in another order"] += 1; continue
        bad.append((fn, rest))
    return bad

def main():
    args = [x for x in sys.argv[1:] if x != "-v"]; verbose = "-v" in sys.argv
    db, da = args[0], args[1]; only = args[2:]
    st = Stats(); nbad = 0; files = 0
    for f in sorted(os.listdir(db)):
        if not f.endswith(".c") or not os.path.exists(os.path.join(da, f)) or not jdf_of(os.path.join(da, f)): continue
        if only and f not in only: continue
        files += 1
        bad = compare(os.path.join(db, f), os.path.join(da, f), st, verbose)
        for fn, rest in bad:
            nbad += 1; print(f"UNEXPLAINED {f}: {fn}")
            for x, y in rest[:(50 if verbose else 3)]:
                for l in x[:12]: print("   - " + l[:230])
                for l in y[:12]: print("   + " + l[:230])
                print("   .")
    print(f"files {files}")
    ren = st.pop("_renumbered", set())
    for k in sorted(st): print(f"  {k}: {st[k]}")
    print("  files with renumbered dependencies: " + " ".join(sorted({f for f, _ in ren})))
    print(f"unexplained functions: {nbad}")
    sys.exit(1 if nbad else 0)

if __name__ == "__main__":
    main()
