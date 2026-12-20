/* Measurement only (LD_PRELOAD): time CUDA's registration (pinning) of host memory, or skip it.
 *   CUDAHOOK_LOG=<file>   one line per call: wall-clock time, bytes, seconds (default: stderr)
 *   CUDAHOOK_NOREG=1      do not register: PaRSEC then transfers from and to pageable memory
 *   CUDAHOOK_CHUNKS=<k>   register the range as k pieces, each from its own thread (and unregister them the same way)
 *   CUDAHOOK_KEEP=1       keep a range registered when PaRSEC unregisters it, reuse the registration when PaRSEC registers
 *                         the same range again, and unregister when the range is freed
 *   CUDAHOOK_QUERY_PAUSE_NS=<n>  after a cudaEventQuery that finds its event not complete, spin for n ns before
 *                         returning: the threads that manage the GPUs then poll less often
 * Build: gcc -O2 -fPIC -shared cudahook.c -o cudahook.so -ldl -lpthread */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
typedef int cudaError_t;
static double clk(clockid_t c) { struct timespec t; clock_gettime(c, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static FILE *out(void) {
    static FILE *f;
    if (!f) { const char *p = getenv("CUDAHOOK_LOG"); f = p ? fopen(p, "a") : NULL; if (!f) f = stderr; setvbuf(f, NULL, _IOLBF, 0); }
    return f;
}
static size_t last_bytes;
static cudaError_t (*real_reg)(void *, size_t, unsigned int);
static cudaError_t (*real_unreg)(void *);
#define MAXK 64
#define MAXR 16
struct piece { void *p; size_t len; unsigned int flags; cudaError_t rc; };
static struct { void *base; int k; struct piece pc[MAXK]; } regs[MAXR];
static void *reg_thread(void *a) { struct piece *q = a; q->rc = real_reg(q->p, q->len, q->flags); return NULL; }
static void *unreg_thread(void *a) { struct piece *q = a; q->rc = real_unreg(q->p); return NULL; }
static cudaError_t run(int r, void *(*fn)(void *)) {
    pthread_t th[MAXK]; cudaError_t rc = 0;
    for (int i = 0; i < regs[r].k; i++) pthread_create(&th[i], NULL, fn, &regs[r].pc[i]);
    for (int i = 0; i < regs[r].k; i++) { pthread_join(th[i], NULL); if (regs[r].pc[i].rc) rc = regs[r].pc[i].rc; }
    return rc;
}
static struct { void *p; size_t size; } kept[MAXR];
static int nkept;
extern void __libc_free(void *);
void free(void *p) {
    if (nkept && p) for (int i = 0; i < MAXR; i++) if (kept[i].p && (char *)kept[i].p >= (char *)p && (char *)kept[i].p < (char *)p + 4096) {
        double t = clk(CLOCK_MONOTONIC); cudaError_t rc = real_unreg(kept[i].p);
        fprintf(out(), "cudahook unregister-at-free wall %.3f bytes %zu seconds %.3f rc %d\n", clk(CLOCK_REALTIME), kept[i].size, clk(CLOCK_MONOTONIC) - t, rc);
        kept[i].p = NULL; nkept--;
    }
    __libc_free(p);
}
cudaError_t cudaHostRegister(void *ptr, size_t size, unsigned int flags) {
    if (!real_reg) real_reg = (cudaError_t (*)(void *, size_t, unsigned int))dlsym(RTLD_NEXT, "cudaHostRegister");
    if (!real_unreg) real_unreg = (cudaError_t (*)(void *))dlsym(RTLD_NEXT, "cudaHostUnregister");
    last_bytes = size;
    if (getenv("CUDAHOOK_NOREG")) { fprintf(out(), "cudahook register skipped wall %.3f bytes %zu\n", clk(CLOCK_REALTIME), size); return 0; }
    if (nkept) for (int i = 0; i < MAXR; i++) if (kept[i].p == ptr && kept[i].size == size) {
        fprintf(out(), "cudahook register reused wall %.3f bytes %zu\n", clk(CLOCK_REALTIME), size); return 0; }
    int k = getenv("CUDAHOOK_CHUNKS") ? atoi(getenv("CUDAHOOK_CHUNKS")) : 1, r = -1;
    if (k > MAXK) k = MAXK;
    if (k > 1 && size >= ((size_t)k << 24)) for (int i = 0; i < MAXR; i++) if (!regs[i].base) { r = i; break; }
    double w = clk(CLOCK_REALTIME), t = clk(CLOCK_MONOTONIC); cudaError_t rc;
    if (r < 0) { k = 1; rc = real_reg(ptr, size, flags); }
    else {   /* pieces that meet on a page boundary */
        uintptr_t b = (uintptr_t)ptr, e = b + size, at = b;
        regs[r].base = ptr; regs[r].k = k;
        for (int i = 0; i < k; i++) {
            uintptr_t next = (i == k - 1) ? e : ((b + (size / k) * (i + 1)) & ~(uintptr_t)4095);
            regs[r].pc[i].p = (void *)at; regs[r].pc[i].len = next - at; regs[r].pc[i].flags = flags; at = next;
        }
        rc = run(r, reg_thread);
    }
    fprintf(out(), "cudahook register wall %.3f bytes %zu flags %u seconds %.3f rc %d pieces %d\n", w, size, flags, clk(CLOCK_MONOTONIC) - t, rc, k);
    return rc;
}
cudaError_t cudaHostUnregister(void *ptr) {
    if (!real_unreg) real_unreg = (cudaError_t (*)(void *))dlsym(RTLD_NEXT, "cudaHostUnregister");
    if (getenv("CUDAHOOK_NOREG")) { fprintf(out(), "cudahook unregister skipped wall %.3f\n", clk(CLOCK_REALTIME)); return 0; }
    if (getenv("CUDAHOOK_KEEP") && last_bytes >= ((size_t)1 << 24)) {
        for (int i = 0; i < MAXR; i++) if (kept[i].p == ptr) { fprintf(out(), "cudahook unregister kept wall %.3f\n", clk(CLOCK_REALTIME)); return 0; }
        for (int i = 0; i < MAXR; i++) if (!kept[i].p) { kept[i].p = ptr; kept[i].size = last_bytes; nkept++; fprintf(out(), "cudahook unregister kept wall %.3f bytes %zu\n", clk(CLOCK_REALTIME), last_bytes); return 0; }
    }
    double w = clk(CLOCK_REALTIME), t = clk(CLOCK_MONOTONIC); cudaError_t rc; int r = -1;
    for (int i = 0; i < MAXR; i++) if (regs[i].base == ptr) { r = i; break; }
    if (r < 0) rc = real_unreg(ptr); else { rc = run(r, unreg_thread); regs[r].base = NULL; }
    fprintf(out(), "cudahook unregister wall %.3f bytes %zu seconds %.3f rc %d\n", w, last_bytes, clk(CLOCK_MONOTONIC) - t, rc);
    return rc;
}

/* PaRSEC's device-manager threads poll their streams with cudaEventQuery; every call takes a lock shared by all threads. */
cudaError_t cudaEventQuery(void *ev) {
    static cudaError_t (*real)(void *);
    static long pause_ns = -1;
    if (!real) real = (cudaError_t (*)(void *))dlsym(RTLD_NEXT, "cudaEventQuery");
    if (pause_ns < 0) { const char *e = getenv("CUDAHOOK_QUERY_PAUSE_NS"); pause_ns = e ? atol(e) : 0; }
    cudaError_t rc = real(ev);
    if (rc && pause_ns > 0) {
        struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
        do { __builtin_ia32_pause(); clock_gettime(CLOCK_MONOTONIC, &b); } while ((b.tv_sec - a.tv_sec) * 1000000000L + (b.tv_nsec - a.tv_nsec) < pause_ns);
    }
    return rc;
}
