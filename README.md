# Technical report for ICLDisco/dplasma#188

**[report-188.pdf](report-188.pdf)**: revision 3, 17 December 2026. Revision 2 is in commit d6c354d5 of this branch, revision 1 (evaluated `d77c5c9e`) in commit 66feb521.

| | |
|---|---|
| Pull request | ICLDisco/dplasma#188, branch `QingleiCao:fix/wrapper-potrf-geqrf-getrf` |
| Evaluated commit | `0f19c0f0` (eight commits on `0fcf0f73`) |
| Baseline | ICLDisco/dplasma master `0fcf0f73` |
| PaRSEC | `98debcdef` (the submodule commit of `0fcf0f73`) in every build |
| Replaces | QingleiCao/dplasma#1, #3, #5, #11 |

The pull request combines four fixes: NULL registration hooks in wrapped collections, the potrf/poinv cuSOLVER workspace of each precision, QR's GPU workspaces (fixes #110), and the LU panel join (fixes #18).

Revision 2 adds commit `0f19c0f0`, found in review: each QR taskpool owns its `ztsmqr` scratch on every GPU stream, instead of PaRSEC's per-stream buffers, which keep the size of the first QR of the process. Every QR result and every test suite was rerun on `0f19c0f0` (`logs/ws/`, `repro-wsize/`); the other results of revision 1 are kept, because the commit changes nothing their testers execute (report, Section 4.2).

Revision 3 changes no code and no result of revision 2. It adds a PaRSEC defect found in the review of revision 2 and not fixed by the pull request (report, Section 8.1, Table 8; `repro-info/`): growing a device's array of per-device info records (`parsec/class/info.c:270` at `98debcdef`) damages the record pointer of a taskpool that is kept alive while a later one starts on the same device, and destroying that taskpool then crashes. Master's potrf reaches it; with `0f19c0f0`, QR does too.

## Layout

- `report-188.pdf`: the report.
- `report/`: LaTeX sources. `report/scripts/make_report.py` reads `logs/` and writes `report/gen/*.tex`, `report/figs/fig_v100_potrf.pdf` and `report/figs/fig_qr_perf.pdf`; it reads `repro-wsize/` and `repro-info/` too. `report/figs/pr11/` is copied from the `pr11-report` branch (fork PR #11), whose data and scripts are there.
- `logs/`: every log of the runs in the report.
  - `methane-*`, `nullhooks-*`, `geqrf-a100-*`, `sanitize-*`: the A100, run directly on methane.
  - `onecore2/` and `onecore2-summary.txt`: the getrf one-core runs. The `onecore-*` files at the top level come from an earlier version of that step whose log names collided; the report does not use them.
  - `leconte-*`: the V100s, Slurm job 79888.
  - `build-*.rev`: the commits each build was made from.
  - `ws/`: revision 2, on `0f19c0f0`. `methane-*` on the A100 (reproducer, QR shapes, QR timing against revision 1, full suite); `hexane-*` in Slurm job 80201 on hexane, one H100 PCIe and one V100-PCIE-16GB (suites, QR on one and two GPUs, reproducer case B, QR timing). The H100 had 33,847 MiB in use and 67 % utilization from another process when the job started. `logs/hexane-ws-80201.out` is the job's output.
- `logs/*.filtered.log`: nine of master's V100 logs reached 0.3 to 5.8 GB, because one task declined millions of times and each decline prints the same two warning lines. Each filtered log counts those lines, then keeps every other line. The full logs (81 MB gzip) are kept with the build, not here.
- `scripts/`: the scripts that ran everything.
  - `build.sh`: configure and build.
  - `methane.sh`, `onecore2.sh`, `sanitize.sh`: the A100 runs.
  - `leconte.sh`: the Slurm job on the V100s.
  - `methane-ws.sh`, `hexane-ws.sh`, `leconte-ws.sh`: revision 2. The last two differ only in the node and log names; both were submitted, hexane's started first, and leconte's (80200) was cancelled before it ran.
  - `tools/bufsize.cu`: prints what `cusolverDn?potrf_bufferSize` returns.
  - `nullhooks.experiment.patch`: the test-only tester change for the NULL-hook runs. It is not part of the pull request.
- `repro-wsize/`: the two-QR reproducer (revision 2): a copy of the generated `testing_dgeqrf.c` with an optional first QR, its `build.sh` and `run.sh`, and the logs of revision 1 (`logs-d77c5c9e/`) and of `0f19c0f0` (`logs-fix/`). See its README; the binaries are not kept.
- `repro-info/`: the PaRSEC info-array check (revision 3): a unit test of the array growth with and without the one-line fix, the reproducer with its first QR kept alive (`0f19c0f0`), master's potrf tester with a first potrf kept alive, their `build.sh` and `run.sh`, and the logs. See its README; the binaries are not kept.

## Rebuild

```
cd report
python3 scripts/make_report.py                # needs git access to the evaluated tree (SRC at the top of the script)
tectonic -X compile report.tex
```
