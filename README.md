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

## Look-ahead window sweep (guyot), added 2026-12-12

Experiment only: `scripts/lookahead-override.experiment.patch` lets `DPLASMA_LOOKAHEAD=<w>` override the
multi-rank window returned by `dplasma_aux_getGEMMLookahead` (default 2 here). It is applied to the tip of #10
(38d5a5b6) in a separate build (`build-lk`, traced build `prof-lk`) and is **not** part of the PR.
Same layout and transport as the InfiniBand runs above (2 ranks, one per socket, 32 cores each, UCX `rc_x`).

- `figures/fig_lookx.*` – windows 2, 3, 4, 8 and master, 7 repetitions, window order rotated per repetition
  (`data/guyot_lookx/resultslk.csv`, job 76962); `fig_lookx_wide.*` – windows 2 to 64, 5 repetitions
  (`resultslk_wide.csv`, job 76959). Both sweeps shared guyot with other jobs (64 CPUs during 76959,
  96 CPUs of GPU jobs during 76962), so the figures plot GFlop/s paired with window 2 of the same repetition.
- `figures/fig_profile_lk_dsyrk.*` – SYRK `-u L` timelines at windows 2 and 3 (run r1);
  `data/guyot_lookx/trace_stats_lk.csv` – statistics of all 3 traced runs per window (job 76963).
- `data/guyot_lookx/logs/` – Slurm logs (`-x` checks at windows 1, 2, 3, 5, 16; traced times).
- `scripts/sweeplk.sh` (`OUT=... REPS=7 WINDOWS="2 3 4 8"` for 76962), `tracelk.sh`, `stats_lk.py`, `fig_lookx.py`.
  Timelines: `BUILDS="w2:window 2 (default),w3:window 3" TRACE_DIR=<tracesib_lk> RUN=r1/ STEM=fig_profile_lk python fig_profile.py dsyrk`.

