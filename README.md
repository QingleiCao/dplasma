# Technical report for ICLDisco/dplasma#191

**[report-191.pdf](report-191.pdf)**: revision 5, 21 December 2026.

| | |
|---|---|
| Pull request | ICLDisco/dplasma#191, branch `QingleiCao:update-parsec-505a6312` |
| Commits | `f08893e3`: the PaRSEC submodule commit. `cde754a7`: the deprecated dependency properties of 112 JDF files rewritten as `[shape = %{ ... %}]`. `5dfc631e` (evaluated head): `tests/testing_zpotrf_dtd.c` registers its matrix with the devices (first opened as ICLDisco/dplasma#193) |
| Baseline | ICLDisco/dplasma master `6ed3519e` with its PaRSEC, `301bae27` |
| PaRSEC after | `505a6312`, the head of ICLDisco/parsec master on 17 December 2026 |

The report compares three builds: master, the PaRSEC update (`f08893e3`), and the update with shapes (`cde754a7`). Each commit was measured against the one before it: generated C code (second commit), test suites, printed residuals, and interleaved timings on one node, two nodes, and GPUs. Six configurations ran on all three builds in the same jobs.

## Layout

- `report-191.pdf`: the report.
- `report/`: LaTeX sources. `report/build.sh` runs `report/scripts/make_report.py` (master against the update, from `logs/`), then `report/scripts/combine.py`, which runs `shape/report/scripts/make_report.py` (the update against the shapes, from `shape/logs/`), copies its output to `report/gen/shape_*` with every macro prefixed by `Sh`, and writes the table of the three builds; then it builds the PDF with Tectonic. Some numbers of the second generator need the build trees (the count of dependencies left to convert) or `perf`; without them it reuses the cached values in `shape/logs/`.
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
