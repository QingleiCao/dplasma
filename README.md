# Technical report for ICLDisco/dplasma#191

**[report-191.pdf](report-191.pdf)**: revision 1, 20 December 2026.

| | |
|---|---|
| Pull request | ICLDisco/dplasma#191, branch `QingleiCao:update-parsec-505a6312` |
| Evaluated commit | `f08893e3` (one commit on `6ed3519e`: the PaRSEC submodule commit) |
| Baseline | ICLDisco/dplasma master `6ed3519e` with its PaRSEC, `301bae27` |
| PaRSEC after | `505a6312`, the head of ICLDisco/parsec master on 17 December 2026 |

The pull request moves the PaRSEC submodule from `301bae27` (a merge of three then-open PaRSEC pull requests, on no branch of ICLDisco/parsec) to PaRSEC master. The report compares the two builds: test suites, printed residuals, and interleaved timings on one node, two nodes, and GPUs.

## Layout

- `report-191.pdf`: the report.
- `report/`: LaTeX sources. `report/build.sh` runs `report/scripts/make_report.py`, which reads `logs/` and writes every number, table (`report/gen/`) and the figure (`report/figs/fig_change.pdf`), then builds the PDF with Tectonic. `report/analyze.py` is the timing summary on its own; `report/scripts/residuals.py` compares the residuals the suites print.
- `logs/`: every log.
  - `*.csv`: one row per timed or checked run (stage, configuration, build, repetition, time, GFlop/s, exit code, CPU load before the run). `cpu` = one node (methane); `mn`, `mnb` = two nodes (a00 + caffeine); `gpum`, `gpumc`, `gpumc2` = one A100 (methane); `gpu`, `gpuc` = guyot.
  - `<tag>/`: the output of each run (`<configuration>-<before|after>-r<repetition>.log`), the suite logs (`ctest-*.log`, and `*.LastTest.log` with the output of passing tests), and `summary.txt`.
  - `flake/`: repeated runs of `dplasma_dgetrf_1d_mpi`; only the logs of failed runs are kept.
  - `build-*.rev`, `build-*.log`, `configure-*.log`: what each build was made from, and its output.
  - `gemm-check-kills.txt`: the full-size `dgemm -x` runs that were stopped (the tester's check recomputes the product on one core and cannot finish at that size); `dgemm` was checked at N=10000 instead.
- `scripts/`: the scripts that built and ran everything. `common.sh` has the shared functions (`ab` runs one configuration interleaved on both builds).

`before` = master `6ed3519e` + PaRSEC `301bae27`; `after` = `f08893e3` + PaRSEC `505a6312`.
