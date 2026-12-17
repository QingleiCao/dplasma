# Technical report for ICLDisco/dplasma#188

**[report-188.pdf](report-188.pdf)**: revision 1, 17 December 2026.

| | |
|---|---|
| Pull request | ICLDisco/dplasma#188, branch `QingleiCao:fix/wrapper-potrf-geqrf-getrf` |
| Evaluated commit | `d77c5c9e` (seven commits on `0fcf0f73`) |
| Baseline | ICLDisco/dplasma master `0fcf0f73` |
| PaRSEC | `98debcdef` (the submodule commit of `0fcf0f73`) in every build |
| Replaces | QingleiCao/dplasma#1, #3, #5, #11 |

The pull request combines four fixes: NULL registration hooks in wrapped collections, the potrf/poinv cuSOLVER workspace of each precision, QR's GPU workspaces (fixes #110), and the LU panel join (fixes #18).

## Layout

- `report-188.pdf`: the report.
- `report/`: LaTeX sources. `report/scripts/make_report.py` reads `logs/` and writes `report/gen/*.tex` and `report/figs/fig_v100_potrf.pdf`. `report/figs/pr11/` is copied from the `pr11-report` branch (fork PR #11), whose data and scripts are there.
- `logs/`: every log of the runs in the report.
  - `methane-*`, `nullhooks-*`, `geqrf-a100-*`, `sanitize-*`: the A100, run directly on methane.
  - `onecore2/` and `onecore2-summary.txt`: the getrf one-core runs. The `onecore-*` files at the top level come from an earlier version of that step whose log names collided; the report does not use them.
  - `leconte-*`: the V100s, Slurm job 79888.
  - `build-*.rev`: the commits each build was made from.
- `logs/*.filtered.log`: nine of master's V100 logs reached 0.3 to 5.8 GB, because one task declined millions of times and each decline prints the same two warning lines. Each filtered log counts those lines, then keeps every other line. The full logs (81 MB gzip) are kept with the build, not here.
- `scripts/`: the scripts that ran everything.
  - `build.sh`: configure and build.
  - `methane.sh`, `onecore2.sh`, `sanitize.sh`: the A100 runs.
  - `leconte.sh`: the Slurm job on the V100s.
  - `tools/bufsize.cu`: prints what `cusolverDn?potrf_bufferSize` returns.
  - `nullhooks.experiment.patch`: the test-only tester change for the NULL-hook runs. It is not part of the pull request.

## Rebuild

```
cd report
python3 scripts/make_report.py                # needs git access to the evaluated tree (SRC at the top of the script)
tectonic -X compile report.tex
```
