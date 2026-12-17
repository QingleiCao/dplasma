# A PaRSEC info-array defect reachable through QR's GPU scratch (ICLDisco/dplasma#188, report revision 3)

Found in the review of revision 2 (PR head 0f19c0f0). It is a PaRSEC defect, present at the
submodule commit 98debcdef and on PaRSEC master; this pull request does not change PaRSEC.

`parsec_ioa_resize_and_rdlock()` (`parsec/class/info.c:270` at 98debcdef) grows a device's array of
per-device info records with

    memset(&oa->info_objects[oa->known_infos - 1], 0, ns - oa->known_infos);

which clears `ns - known_infos` bytes starting at the last existing entry, instead of
`ns - known_infos` pointers starting at the first new one: growing by one entry clears the low byte
of the last existing record pointer and leaves the new entry as `realloc` returns it. The array
grows when a taskpool that registered a per-device info after the array was last sized runs its
first GPU task on the device. If an earlier taskpool's record is still in the array, its pointer is
corrupted, and destroying that taskpool frees the wrong address. DPLASMA's potrf and poinv (master)
and, with 0f19c0f0, geqrf register such infos; a process reaches the defect when it keeps one of
these taskpools alive (not yet destroyed) while a later one runs on the same device. DPLASMA's
testers destroy each taskpool before creating the next, so no suite test reaches it.

`info_resize_fix.diff` is the one-line fix:
`memset(&oa->info_objects[oa->known_infos], 0, (ns - oa->known_infos) * sizeof(void*));`.
It was tested only by the unit test below, not in a DPLASMA run (that needs a PaRSEC rebuild).

## Files

- `info_resize.c`: unit test of the array growth. Registers an info, constructs its record on a
  device array, registers a second, constructs its record (the array grows), and reads the first
  record again. Exit 1 if it changed.
- `info_resize_fix.diff`: the fix, applied by `build.sh` to a copy of `parsec/class/info.c`
  (`info_fixed.c`) that is linked before `libparsec.a`.
- `repro_keep.c` / `repro_keep.diff`: `../repro-wsize/repro_dgeqrf2.c` plus `REPRO_KEEP=1`, which
  runs the first QR with `dplasma_dgeqrf_New`/`parsec_context_wait` and destroys its taskpool only
  after the main QR and its checks. Lines marked `KEEP`.
- `keep_dpotrf_base.c` / `keep_dpotrf.diff`: master's generated `testing_dpotrf.c` plus `KEEP=1`,
  a first potrf on its own matrix whose taskpool is destroyed only at the end. Lines marked `KEEP`.
- `build.sh`: builds `info_resize` and `info_resize_fixed` against `cuda-after`'s `libparsec.a`,
  `repro_keep` against `cuda-after` (0f19c0f0) and `keep_dpotrf_base` against `cuda-before`
  (0fcf0f73), with the flags of `testing_dgeqrf` and `testing_dpotrf`. The rebuilt `repro_keep`
  and `keep_dpotrf_base` are byte-identical to the binaries of the review (binaries not kept here).
- `run.sh unit|qr|potrf|gdb`: the runs, on methane's A100, directly.
- `logs/`: `unit-*.log` (run with `run.sh unit` while writing revision 3), `keep{1,0}-run*.log`
  (QR), `base-keep{1,0}-run*.log` (master potrf), `gdb-keep.log` (backtrace of one QR crash), and
  `summary.txt`, the exit codes of the review's QR and potrf runs (copied from the terminal output;
  `run.sh` now appends them to `summary.txt` itself).

## Results (methane, A100, 2026-12-17)

| Program | Build | Case | Result |
|---|---|---|---|
| `info_resize` | PaRSEC 98debcdef | first record read again | changed (low byte cleared) 3/3 |
| `info_resize_fixed` | 98debcdef + fix | same | unchanged 3/3 |
| `repro_keep` | PR 0f19c0f0 | first QR kept alive | crash in its Destruct 3/3 (rc 139 once, 134 twice) |
| `repro_keep` | PR 0f19c0f0 | first QR destroyed at once | clean 3/3 |
| `keep_dpotrf_base` | master 0fcf0f73 | first potrf kept alive | crash in its Destruct 2/3 (rc 139), clean 1/3 |
| `keep_dpotrf_base` | master 0fcf0f73 | first potrf destroyed at once | clean 3/3 |

Every run, crashing or not, passed all of its checks before the end (QR: orthogonality,
factorization, solution; potrf: factorization, solution). `gdb-keep.log`: `free` <-
`parsec_info_unregister` <- `dplasma_dgeqrf_Destruct` <- `main`.
