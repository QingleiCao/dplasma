# Evidence for the review fixes on ICLDisco/dplasma#178

Two commits were added to #178 on 2026-12-19 (`28fa356c`, `8cb36084`, on top of `e62f2431`):
the `zger` fix and `DPLASMA_FULL_CONVERSION` OFF by default. This branch holds what backs them and the
two items that were left open.

- `report-178.pdf`: the technical report (added with its sources in `report/`).
- `repro/`: reproducers. Compile one against a DPLASMA build directory with `scripts/mk.sh`
  (it reuses the compile and link lines of `tests/testing_dpotrf`); the paths at the top of the scripts
  are those of the machine the runs were made on.
  - `repro_lu.c`: `dgetrf_1d`, `dlaswp`, `dgetrf_incpiv` on LAPACK storage against tile storage
    (`-N 378 -t 19 -i 7 -c 4`; `NO_GETRF1D=1` or `NO_LAPGETRF1D=1` in the environment skip the first steps).
  - `repro_lu_view.c`: the same on a view of a larger LAPACK matrix.
  - `repro_ger.c`: `dger` with `mb != nb` (`-M 256 -N 256 -t 32 -T 64 -c 4`).
  - `repro_lapack.c`, `repro_lapack_mem.c`, `repro_lapack_low.c`: `dgemm` and `dpotrf` on LAPACK storage
    against tile storage, with timing and memory (`-N 8000 -t 256 -c 32`), and on a GPU (`-g 1`).
- `scripts/`: build, run and Slurm scripts.
- `logs/`: the logs the report is generated from (compile logs left out). Build names:
  `base` = master `0fcf0f73`; `head` = #178 at `e62f2431`; `head-off` = the same built with
  `-DDPLASMA_FULL_CONVERSION=OFF`; `min` = #178 at `8cb36084`; `fix`, `fix-on` = `8cb36084` plus the two
  patches below, with the option OFF and ON (built as `96e8f0cc`, the same tree).
- `patches/`: two changes that are NOT in #178, on top of `8cb36084`:
  - `0001`: the three LU routines that work in place keep the LAPACK layout whatever the option says;
  - `0002`: `data_of` of the wrapper returns the location-typed data for a partial tile again,
    created once per tile and released at unwrap.
