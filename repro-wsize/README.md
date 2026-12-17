# Two GPU QRs of different tile sizes in one process (ICLDisco/dplasma#188 review)

PaRSEC (98debcdef) sizes a GPU stream's two workspaces on the first
`parsec_device_pop_workspace()` and frees them only in `parsec_devices_release_memory()`.
`zgeqrf`'s `ztsmqr` GPU body at revision 1 of the PR (d77c5c9e) asks for `max(mb,nb)*ib` elements,
so a later QR with a larger request reuses the smaller buffers. Commit 0f19c0f0 gives each QR
taskpool its own buffer per stream instead (the report, Section 3.3).

- `repro_dgeqrf2.c` / `repro_dgeqrf2.diff`: copy of the generated `testing_dgeqrf.c`
  (`testing_dgeqrf.orig.c`) with an optional first QR (`REPRO_FIRST_NB/IB/N`, its matrices kept
  until the end), `REPRO_RELEASE=0` to skip the release after each QR (default 1, as the tester),
  and a dump of each stream's PaRSEC workspace addresses in units of the zone (512 KiB).
  Changes are marked `REPRO`. Without `REPRO_*` variables it factorizes as `testing_dgeqrf`.
- `build.sh`: compiles and links it statically with the flags of `cuda-after/tests/testing_dgeqrf`.
  Two binaries were built (not kept here): `repro_dgeqrf2-d77c5c9e` against revision 1's library,
  `repro_dgeqrf2` against 0f19c0f0's.
- `run.sh all` (`BIN=...`, `LOGDIR=...`): 3 repetitions of 4 cases on methane's A100; main QR
  `-M 7680 -N 7680 -t 1536 -i 96 -x -g 1 -c 16`. Results in `<logdir>/summary.txt`.
  - `logs-d77c5c9e/`: revision 1 (and one sanity run).
  - `logs-fix/`: 0f19c0f0 (run by `scripts/methane-ws.sh`).

| Case | First QR | Release before main QR | Revision 1 (d77c5c9e) | 0f19c0f0 |
|---|---|---|---|---|
| A | none | yes | 3/3 correct | 3/3 correct |
| B | 3200, nb 320, ib 32 (80 KiB request, 1 unit) | no | 3/3 wrong: factorization residual NaN, 5.3e14, 1.8e12; no error printed | 3/3 correct |
| C | same as B | yes | 3/3 correct | 3/3 correct |
| D | 4608, nb 1536, ib 96 (same request as main) | no | 3/3 correct | 3/3 correct |

Every correct run prints the same residuals (`||A-QR||` 3.413789e-03, `||I-Q'Q||` 2.526618e-01).
In B with revision 1, the main QR asks for 1,179,648 B (3 units) and gets the first QR's 1-unit
buffers, which sit in adjacent units (e.g. 26 and 27). With 0f19c0f0 the dump shows no PaRSEC
workspace on any stream: the stack is no longer used.
