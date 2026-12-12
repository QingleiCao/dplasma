# Report assets for QingleiCao/dplasma#10

Figures, raw data and scripts behind the report in the description of
[QingleiCao/dplasma#10](https://github.com/QingleiCao/dplasma/pull/10)
(look-ahead control dependencies for SYRK/HERK/SYR2K/HER2K/SYMM/HEMM).
This branch holds report material only; it shares no history with the code.

- `figures/` – PNG (embedded in the PR) and PDF of every figure.
- `data/results.csv` – every timed run of the A/B sweep (1, 4, 8 ranks; 5 runs per case).
- `data/trace_stats.csv` – per-trace statistics from the PaRSEC traces (3 traces per case, 4 ranks).
- `data/*.rss` – per-rank RSS samples (20 ms) used by `fig_rss`.
- `scripts/` – build, sweep, trace collection and plotting scripts. They expect the layout
  `$BENCH_DIR/{src-base,src-pr,build-base,build-pr,prof-base,prof-pr,traces}`.

Builds: upstream ICLDisco/dplasma 025f3a36 ("base") and the same commit plus the five commits
of #10 ("pr"), both against PaRSEC 98debcde, Release, MKL sequential, CPU only.
Tracing: `-DPARSEC_PROF_TRACE=ON`, run with `PARSEC_MCA_mca_pins=task_profiler`
and `PARSEC_MCA_profile_filename=<prefix>`, read with PaRSEC's `pbt2ptt`.

## Two ranks over InfiniBand (guyot), added 2026-12-12

- `figures/fig_perfib.*`, `fig_breakdown_ib.*`, `fig_profile_ib_dsyrk.*` (`-u L`), `fig_profile_ibU_dsyrk.*` (`-u U`).
- `data/guyot_ib/resultsib.csv` – every timed run: 2 ranks on guyot (AMD EPYC 7742, one rank per socket,
  32 cores each, 1x2 grid), 6 kernels x L/U x 5 runs, `net=ib` (UCX `rc_x` on `mlx5_5:1`, no shared memory,
  so all rank-to-rank traffic goes through the HCA in loopback) and `net=shm` (control: ob1 + sm).
  `ib_rcv_mb` is the HCA's `port_rcv_data` delta per run.
- `data/guyot_ib/trace_stats_ib*.csv` – per-trace statistics (3 traces per case; traces written to node-local /tmp).
- `data/guyot_ib/logs/` – Slurm job logs (correctness checks, transport selection, OSU bandwidth, traced vs untraced times).
- `scripts/sweepib.sh`, `traceib.sh`, `traceibU.sh`, `ibcheck.sh` (Slurm jobs), `stats_ib.py`, `fig_perfib.py`.
  Plot the IB breakdown with `STATS=trace_stats_ib.csv CORES=64 STEM=fig_breakdown_ib XMAX=520 python fig_breakdown.py`
  and the timelines with `TRACE_DIR=<tracesib> NTHREADS=32 RUN=r2/ STEM=fig_profile_ib python fig_profile.py dsyrk`.
