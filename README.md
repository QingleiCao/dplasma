# Technical report for ICLDisco/dplasma#191

**[report-191.pdf](report-191.pdf)**: revision 7, 22 December 2026.

| | |
|---|---|
| Pull request | ICLDisco/dplasma#191, branch `QingleiCao:update-parsec-505a6312` |
| Evaluated | `4cbc8396`, with PaRSEC `e444c780` |
| Baseline | `b32ababb`, the merge base with ICLDisco/dplasma master, with its PaRSEC, `301bae27` |
| Commits | `ef753dd7`: the PaRSEC submodule. `1af89d60`: the deprecated dependency properties of 112 JDF files rewritten as `[shape = %{ ... %}]`. `b55845b7`: `tests/testing_zpotrf_dtd.c` registers its matrix with the devices. `4cbc8396`: every shape but one spelled as a `SHAPE_*` macro |

Two CSV files are embedded in the PDF: every timed run relative to the median of master, and the outcome of 226 additional runs on both builds.

## Layout

- `report-191.pdf`: the report.
- `report/`: LaTeX sources. `report/build6.sh` builds revisions 6 and 7: `report/scripts/r6.py` writes the numbers, tables, figure and CSV files from the logs of the evaluated commit, and Tectonic compiles. Without those logs it uses the files in `report/gen/`. `report/build.sh` regenerates the tables of earlier commits from `logs/`, `shape/logs/` and `dtd/logs/`.
- `head6/`: revisions 6 and 7, master `b32ababb` against `4cbc8396`.
  - `head6/scripts/`: `build.sh` (the builds), `suite.sh` and `extra.sh` with `env.sh` (suites without GPU, four-rank runs, LAPACK storage with `testing_lap.c`), `cpu.sh`, `mn.sh`, `gpu.sh`, `gpusuite.sh` with `common.sh` (timings and GPU suites), `gen.sh`, `gencmp.sh` (generated code; the comparison tools are in `shape/tools/`), `cmpobj.py`, `cmpobj2.py` (object files before and after the `SHAPE_*` commit).
  - `head6/data/`: `pr191-performance.csv`, `pr191-checks.csv` (the embedded files), `tests.csv` (status of every GPU test on both builds), `gencmp.txt`, `cmp_groups.txt`. The raw logs, which hold absolute rates, are not published.

The directories below belong to revisions 1 to 5, which compared master `6ed3519e` (PaRSEC `301bae27`), the PaRSEC update `f08893e3` (PaRSEC `505a6312`), the shapes `cde754a7` and the DTD tester `5dfc631e`. Appendix B.3 of the report uses some of their results, labelled as such. Revision 5 itself: commit `abe7a7b7` of this branch.

- `logs/`, `scripts/`: master against the update.
  - `*.csv`: one row per timed or checked run. `cpu` = one node (methane); `mn`, `mnb` = two nodes (a00 + caffeine); `gpum`, `gpumc`, `gpumc2` = one A100 (methane); `gpu`, `gpuc` = guyot.
  - `<tag>/`: the output of each run (`<configuration>-<before|after>-r<repetition>.log`), the suite logs (`ctest-*.log`, and `*.LastTest.log` with the output of passing tests), and `summary.txt`. `before` = master, `after` = `f08893e3`.
  - `flake/`: repeated runs of `dplasma_dgetrf_1d_mpi`; only the logs of failed runs are kept.
  - `build-*.rev`, `build-*.log`, `configure-*.log`: what each build was made from, and its output.
  - `gemm-check-kills.txt`: the full-size `dgemm -x` runs that were stopped (the tester's check recomputes the product on one core); `dgemm` was checked at N=10000 instead.
  - `slow*.csv`, `slow*/`, `slowcpu*`: the three builds side by side (`slow.sh`, `slow2.sh`, `slow3.sh`, `slow4.sh`, `slow5.sh`, `slowcpu.sh`). Arm `O` = master, `N` and `C` = `f08893e3` (one binary, two sets of runs), `S` = `cde754a7`. `slow4` samples the network counters during the run (`netsample.py`); `slow5` runs every rank under `perf` (`perfwrap.sh`; the `perf.data` files are not kept, their symbol tables `*.sym.txt` are).
  - `g8*.csv`, `g8*/`: one to eight A100s on guyot. `g8`, `g8d` (`g8.sh`, `g8d.sh`): arms `O` = master, `N` = `f08893e3`, `S` = `cde754a7`, `X` = `S` with `device_shift_completion=1`; phase `stat` = timed runs under `perf stat` with an `nvidia-smi` sample every 100 ms (`.stat`, `.smi`), `record` = `perf record` (`.sym.txt`, `.dso.txt`), `check` = `-x`. `g8c`, `g8e`, `g8f` (`g8c.sh`, `g8e.sh`, `g8f.sh`): the shapes build (`g8f`: master and `f08893e3`) with `scripts/proto/cudahook.c` preloaded, which times `cudaHostRegister` and `cudaHostUnregister` (`.hook`) and emulates the candidates; the arms are listed at the top of each script; phase `cg` = `perf record` with call graphs during the kernel (`.sym.txt`, `.incl.txt`, `.callers.txt`). `scripts/proto/testing_dpotrf_dtd_pin.patch` is the change to the generated DTD tester that registers its matrix (`DTD_PIN=1`). Neither tool is part of the pull request. `g8smoke`, `g8csmoke*`: trial runs, among them the rejected registration in pieces. `report/scripts/g8.py` prints every comparison and, with `--tex`, writes `report/gen/numbers_g8.tex` and `report/gen/tab_g8*.tex`.
- `dtd/`: the third commit, the head against the shapes.
  - `dtd/scripts/`: `build.sh c191` (the build of the head), `f6.sh` with `lib.sh` and `common.sh` (the job on guyot: arms `M` = master, `S` = `cde754a7`, `F` = `5dfc631e`, in rotating order), `cpusuite.sh` (the suite without GPU, methane). The scripts also hold the cases of measurements that are not part of this pull request.
  - `dtd/logs/f6.csv`: one row per timed or checked run. `dtd/logs/f6/`: the output of each run (`.log`), the registrations seen by the preloaded library `scripts/proto/cudahook.c` (`.hook`), the GPU samples (`.smi`), `perf stat` counters (`.stat`), the suite logs and `summary.txt`. `dtd/logs/cpusuite/`: the suite without GPU.
  - Analysis: `report/scripts/fx.py`, `report/scripts/fx_tex.py c191` (they read the logs from the directory the job wrote them to).
- `shape/`: the update against the shapes.
  - `shape/tools/`: `to_shape.py` (the conversion; `--check` lists the cases), `jdfdeps.py` (the JDF dependency parser it uses), `gencmp.py` (comparison of the generated C code of two builds), `cmp_groups.py` (which dependencies of a flow share a datatype).
  - `shape/logs/*.csv`: `cpu` = one node (methane); `ovh`, `ovh2` = small tiles (serotonin); `mn` = two nodes; `gpum` = one A100 (methane); `gpu` = guyot. `before` = `f08893e3`, `after` = `cde754a7`.
  - `shape/logs/<tag>/`: as above; `prec` = four precisions, `dbg` = Debug.
  - `shape/logs/cov-cpu/`, `cov-gpu/`: the receives that a shape sizes, as logged by an instrumented build (`shape/scripts/coverage-instrumentation.patch`, not part of the pull request).
  - `shape/logs/perf/`: `perf stat` counters and the symbol shares of `perf record` with small tiles.
  - `shape/logs/gencmp-*.txt`, `cmp_groups-*.txt`: the output of the two comparison tools (`sd` = two precisions, `sdcz` = four).
  - `shape/scripts/`: the job scripts. `fixtrsm.sh` reran the `dtrsm` configurations of `ovh.sh`, `ovh2.sh` and `perfstat.sh` with `-u L`: the first runs passed no `uplo`, the kernel returned with an error, and they were discarded.
