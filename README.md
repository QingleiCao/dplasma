# Technical report for ICLDisco/dplasma#177

This branch shares no history with the code. It holds the technical report of
[ICLDisco/dplasma#177](https://github.com/ICLDisco/dplasma/pull/177) (paced GPU GEMM: block sizes out of
range on long, thin matrices), its sources, the raw logs and the scripts that produced them.

- **[report-177.pdf](report-177.pdf)**: the current report. The revision, the evaluated commit and the
  baselines are on its first page.
- `report/`: LaTeX sources (`tectonic -X compile report.tex`), and `figures/fig_block.tex`, the TikZ
  source of Figure 1 (a schematic, not data).
- `data/methane-merge/`: methane (one A100, the host of the CI NVIDIA runner). These are the GPU tests and
  direct `testing_dgemm -x` runs of master 025f3a36 (`mastercur-*`) and of the PR merged into master
  (`177merge-*`), with PaRSEC 98debcdef or, for `*-895-dbg`, 9ae52c665 (ICLDisco/parsec#895). Table 1 of
  the report comes from these.
- `data/guyot-77148/`: b, c, d read with gdb on two A100 GPUs per process, before (`177prev`, 9debf96a) and
  after (`177v2`, the review round) commit 2 (`bcd.csv`, Table 3). That job (`scripts/job-177v2.sh`) built
  the PR's own tree on PaRSEC 98debcdef and was stopped after its gdb step; report Section 5 explains why
  these values still hold for the merged tree.
- `data/guyot-77156/`: Slurm job 77156 on guyot, two A100 GPUs per process, on the merge trees
  (`177prevmerge` = 9debf96a merged into master, `177merge` = the PR head merged into master, `mastercur`
  = master, `177merge-dbg` = assertions). It holds gdb read-outs of b, c and d, the `-x` checks, the
  device statistics (`*-stats.log`), seven alternating timed runs (`*-t[1-7].log`), the 11-shape sweep
  (`sweep-*.log`) and `ctest -L gpu`. Its CSV files (made by `scripts/collect.py`) feed Tables 2 and 4 and
  Figure 2.
- `data/guyot-77385/`: Slurm job 77385 on guyot (`scripts/job-177timing.sh`), same builds and launch: 21
  timed runs per version and configuration in ABBA order (`*-t*.log`, Table 4), three more
  statistics runs each (`*-stats[2-4].log`, Table 4, Figure 2b), and the 11-shape sweep and `ctest -L gpu`
  with assertions on PaRSEC #895 (`sweep-177merge-895-dbg-*.log`, `ctest-gpu-177merge-895-dbg.log`,
  Table 2).
- `data/guyot-77482/`: Slurm job 77482 on guyot (`scripts/job-177c.sh`), same builds: 11 GEMMs per launch
  (`--nruns 11`, the first dropped in the analysis), 6 launches per version, configuration and CPU layout
  in ABBA order (`<version>-<orig|bound>-<A|B>-n<i>.log`; `orig` is the layout the report calls taskset;
  `nruns.csv`, Table 4, Figure 2c), and the N=2580 sweep shape 10 times with assertions and PaRSEC #895 on
  the PR (`177merge-895-dbg`) and on master (`mastercur-895-dbg`) (`sweep-*.log`, `sweep.csv`, Section 4).
- `scripts/`:
  - `build3.sh`: the CMake builds.
  - `run-177merge-methane.sh`: the methane runs.
  - `job-177merge.sh`: the two-GPU Slurm job 77156 (traffic, timing, sweep, ctest).
  - `job-177timing.sh`: job 77385. It does 21 timed runs per case in ABBA order, 3 more statistics runs,
    and the sweep and ctest with assertions on PaRSEC #895. Submit it with `sbatch -w guyot`
    (`job-177c.sh` has it built in): one node in the partition has no GPU driver.
  - `job-177c.sh`: job 77482. It times commit 2 with 11 GEMMs per
    launch (`--nruns 11`) in two CPU layouts, and repeats the N=2580 sweep shape 10 times with
    assertions and PaRSEC #895 on the PR and on master (`mastercur-895-dbg`).
  - `collect.py` and `fig_dsize.py`: turn the jobs' logs into CSV files and Figure 2
    (`fig_dsize.py <figures dir> <data dir> [<data dir> ...]`).
  - `bcd_replica.py`: a Python copy of the sizing formulas, used only to pick the configurations.

Merge trees are made with `git merge-tree --write-tree icl/master <commit>` and exported with
`git archive`. Building the PR branch alone against master's PaRSEC is not a consistent combination; see
report Section 6.
