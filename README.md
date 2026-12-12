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
  after (`177v2`, the review round) commit 2 (`bcd.csv`, Table 2). That job (`scripts/job-177v2.sh`) built
  the PR's own tree on PaRSEC 98debcdef and was stopped after its gdb step; report Section 5 explains why
  these values still hold for the merged tree.
- `scripts/`:
  - `build3.sh`: the CMake builds.
  - `run-177merge-methane.sh`: the methane runs.
  - `job-177merge.sh`: the two-GPU Slurm job (traffic, timing, sweep, ctest); pending in revision 1.
  - `collect.py` and `fig_dsize.py`: turn that job's logs into CSV files and a figure.
  - `bcd_replica.py`: a Python copy of the sizing formulas, used only to pick the configurations.

Merge trees are made with `git merge-tree --write-tree icl/master <commit>` and exported with
`git archive`. Building the PR branch alone against master's PaRSEC is not a consistent combination; see
report Section 6.
