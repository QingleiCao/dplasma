# Test-only instrumentation, never committed: timestamp every call of CORE_zgetrf_rectil by every panel
# thread (enter, end of its own work = "join", return) when GETRF_TRACE_DIR is set; dump at exit to
# $GETRF_TRACE_DIR/trace.<pid>.txt as "key thidx thcnt t_enter t_join t_return" (ns, CLOCK_MONOTONIC).
# key = address of the panel's first tile, identical for all threads of one panel.
# Without the closing barrier (base) t_join == t_return.
import sys
p = sys.argv[1] + '/src/cores/core_zgetrf_rectil.c'
s = open(p).read()
inc = '#include "common.h"\n'
assert s.count(inc) == 1
s = s.replace(inc, inc + r'''#include <stdio.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
typedef struct { uintptr_t key; int thidx, thcnt; long long te, tj, tr; } getrf_trace_rec_t;
#define GETRF_TRACE_MAX 65536
static getrf_trace_rec_t getrf_trace_buf[GETRF_TRACE_MAX];
static int getrf_trace_n = 0, getrf_trace_on = -1;
static long long getrf_now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1000000000LL + ts.tv_nsec; }
static void getrf_trace_dump(void) {
    char fn[512]; snprintf(fn, sizeof fn, "%s/trace.%d.txt", getenv("GETRF_TRACE_DIR"), (int)getpid());
    FILE *f = fopen(fn, "w"); if (!f) return;
    int n = getrf_trace_n < GETRF_TRACE_MAX ? getrf_trace_n : GETRF_TRACE_MAX;
    for (int i = 0; i < n; i++) { getrf_trace_rec_t *r = &getrf_trace_buf[i];
        fprintf(f, "%lx %d %d %lld %lld %lld\n", (unsigned long)r->key, r->thidx, r->thcnt, r->te, r->tj, r->tr); }
    fclose(f);
}
static int getrf_trace_enabled(void) {
    int on = __atomic_load_n(&getrf_trace_on, __ATOMIC_ACQUIRE);
    if (on < 0) { int v = getenv("GETRF_TRACE_DIR") != NULL, e = -1;
        if (__atomic_compare_exchange_n(&getrf_trace_on, &e, v, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) { if (v) atexit(getrf_trace_dump); on = v; }
        else on = e; }
    return on;
}
static void getrf_trace_rec(uintptr_t key, int thidx, int thcnt, long long te, long long tj, long long tr) {
    int i = __atomic_fetch_add(&getrf_trace_n, 1, __ATOMIC_RELAXED);
    if (i < GETRF_TRACE_MAX) { getrf_trace_rec_t r = { key, thidx, thcnt, te, tj, tr }; getrf_trace_buf[i] = r; }
}
''')
a = '    if ( thidx >= thcnt )\n      return 0;\n'
assert s.count(a) == 1
s = s.replace(a, a + '\n    long long tr_enter = getrf_trace_enabled() ? getrf_now() : 0;\n')
fixed = '    CORE_zbarrier_thread( data, thidx, thcnt );\n\n    return info[0];\n}'
plain = '    }\n\n    return info[0];\n}'
if s.count(fixed) == 1:
    s = s.replace(fixed, '    long long tr_join = tr_enter ? getrf_now() : 0;\n' + fixed.replace('\n\n    return', '\n    if (tr_enter) getrf_trace_rec((uintptr_t)A.mat, thidx, thcnt, tr_enter, tr_join, getrf_now());\n\n    return'))
    print("trace added (with closing barrier) to", p)
else:
    assert s.count(plain) == 1
    s = s.replace(plain, '    }\n\n    if (tr_enter) { long long t = getrf_now(); getrf_trace_rec((uintptr_t)A.mat, thidx, thcnt, tr_enter, t, t); }\n\n    return info[0];\n}')
    print("trace added (no closing barrier) to", p)
open(p, 'w').write(s)
