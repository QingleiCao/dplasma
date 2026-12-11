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
