/*
 * Review reproducer for ICLDisco/dplasma#178 (scratch, not part of the PR).
 * LU on LAPACK storage (parsec_matrix_block_cyclic_lapack_init) vs the same LU
 * on TILE storage, single process, same seed:
 *   1. dgetrf_1d     (wrapper selects CORE_zgetrf_reclap for LAPACK storage)
 *   1b. dlaswp with the TILE-run pivots
 *   2. dgetrf_incpiv
 * Prints max|A_lap - A_tile| / max|A_tile| of the factored A and the IPIV match.
 * usage: ./repro_lu -N 378 -t 19 -i 7
 */
#include "common.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"

#define TILE_MAT(DC, TYPE, mb, nb, m, n) \
    parsec_matrix_block_cyclic_t DC; \
    parsec_matrix_block_cyclic_init(&DC, TYPE, PARSEC_MATRIX_TILE, rank, mb, nb, m, n, 0, 0, m, n, 1, 1, 1, 1, 0, 0); \
    DC.mat = parsec_data_allocate((size_t)DC.super.nb_local_tiles * DC.super.bsiz * parsec_datadist_getsizeoftype(TYPE)); \
    parsec_data_collection_set_key((parsec_data_collection_t*)&DC, #DC);

#define LAP_MAT(DC) \
    parsec_matrix_block_cyclic_t DC; \
    parsec_matrix_block_cyclic_lapack_init(&DC, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_LAPACK, rank, NB, NB, N, N, 0, 0, N, N, 1, 1, 1, 1, 0, 0, N, N); \
    DC.mat = parsec_data_allocate((size_t)N * N * sizeof(double)); \
    parsec_data_collection_set_key((parsec_data_collection_t*)&DC, #DC);

#define FREE_MAT(DC) do { parsec_data_free(DC.mat); parsec_tiled_matrix_destroy((parsec_tiled_matrix_t*)&DC); } while(0)

static double compare(parsec_context_t *parsec, parsec_matrix_block_cyclic_t *lap,
                      parsec_matrix_block_cyclic_t *tile, int rank, int N, int NB)
{
    TILE_MAT(W, PARSEC_MATRIX_DOUBLE, NB, NB, N, N);
    dplasma_dlacpy(parsec, dplasmaUpperLower, (parsec_tiled_matrix_t*)lap, (parsec_tiled_matrix_t*)&W);
    double ref = dplasma_dlange(parsec, dplasmaMaxNorm, (parsec_tiled_matrix_t*)tile);
    dplasma_dgeadd(parsec, dplasmaNoTrans, -1.0, (parsec_tiled_matrix_t*)tile, 1.0, (parsec_tiled_matrix_t*)&W);
    double diff = dplasma_dlange(parsec, dplasmaMaxNorm, (parsec_tiled_matrix_t*)&W);
    FREE_MAT(W);
    return diff / ref;
}

static long ipiv_mismatch(parsec_matrix_block_cyclic_t *a, parsec_matrix_block_cyclic_t *b)
{
    size_t n = (size_t)a->super.nb_local_tiles * a->super.bsiz; long bad = 0;
    for(size_t i = 0; i < n; i++) bad += ((int*)a->mat)[i] != ((int*)b->mat)[i];
    return bad;
}

int main(int argc, char **argv)
{
    int iparam[IPARAM_SIZEOF];
    iparam_default_facto(iparam);
    iparam_default_ibnbmb(iparam, 7, 19, 19);
    parsec_context_t *parsec = setup_parsec(argc, argv, iparam);
    PASTE_CODE_IPARAM_LOCALS(iparam);
    (void)MB; (void)check; (void)loud; (void)P; (void)Q;
    int info1, info2;

    /* 1. GETRF_1D (NO_GETRF1D=1 skips the whole block, NO_LAPGETRF1D=1 only the LAPACK-storage getrf_1d) */
    if( NULL == getenv("NO_GETRF1D") ) {
        LAP_MAT(Al); TILE_MAT(At, PARSEC_MATRIX_DOUBLE, NB, NB, N, N);
        TILE_MAT(Pl, PARSEC_MATRIX_INTEGER, 1, NB, 1, N);
        TILE_MAT(Pt, PARSEC_MATRIX_INTEGER, 1, NB, 1, N);
        dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&Al, 31);
        dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&At, 31);
        double e0 = compare(parsec, &Al, &At, rank, N, NB);
        info1 = getenv("NO_LAPGETRF1D") ? -999 : dplasma_dgetrf_1d(parsec, (parsec_tiled_matrix_t*)&Al, (parsec_tiled_matrix_t*)&Pl);
        info2 = dplasma_dgetrf_1d(parsec, (parsec_tiled_matrix_t*)&At, (parsec_tiled_matrix_t*)&Pt);
        double e1 = compare(parsec, &Al, &At, rank, N, NB);
        long bad = ipiv_mismatch(&Pl, &Pt);
        printf("GETRF_1D     N=%d NB=%d : info %d/%d, input diff %.1e, LU rel.diff %.3e, IPIV mismatches %ld -> %s\n",
               N, NB, info1, info2, e0, e1, bad, (e0 == 0. && e1 < 1e-10 && bad == 0) ? "OK" : "MISMATCH");
        /* 1b. LASWP with the (valid) pivots of the TILE run, on fresh LAPACK and TILE matrices */
        if( NULL == getenv("NO_LASWP") ) {
            LAP_MAT(Bl); TILE_MAT(Bt, PARSEC_MATRIX_DOUBLE, NB, NB, N, N);
            dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&Bl, 51);
            dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&Bt, 51);
            dplasma_dlaswp(parsec, (parsec_tiled_matrix_t*)&Bl, (parsec_tiled_matrix_t*)&Pt, 1);
            dplasma_dlaswp(parsec, (parsec_tiled_matrix_t*)&Bt, (parsec_tiled_matrix_t*)&Pt, 1);
            double e2 = compare(parsec, &Bl, &Bt, rank, N, NB);
            printf("LASWP        N=%d NB=%d : rel.diff %.3e -> %s\n", N, NB, e2, e2 == 0. ? "OK" : "MISMATCH");
            FREE_MAT(Bl); FREE_MAT(Bt);
        }
        FREE_MAT(Al); FREE_MAT(At); FREE_MAT(Pl); FREE_MAT(Pt);
    }
    /* 2. GETRF_INCPIV */
    {
        LAP_MAT(Al); TILE_MAT(At, PARSEC_MATRIX_DOUBLE, NB, NB, N, N);
        TILE_MAT(Ll, PARSEC_MATRIX_DOUBLE, IB, NB, MT*IB, N);
        TILE_MAT(Lt, PARSEC_MATRIX_DOUBLE, IB, NB, MT*IB, N);
        TILE_MAT(Pl, PARSEC_MATRIX_INTEGER, NB, 1, N, NT);
        TILE_MAT(Pt, PARSEC_MATRIX_INTEGER, NB, 1, N, NT);
        dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&Al, 41);
        dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&At, 41);
        info1 = dplasma_dgetrf_incpiv(parsec, (parsec_tiled_matrix_t*)&Al, (parsec_tiled_matrix_t*)&Ll, (parsec_tiled_matrix_t*)&Pl);
        info2 = dplasma_dgetrf_incpiv(parsec, (parsec_tiled_matrix_t*)&At, (parsec_tiled_matrix_t*)&Lt, (parsec_tiled_matrix_t*)&Pt);
        double e1 = compare(parsec, &Al, &At, rank, N, NB);
        long bad = ipiv_mismatch(&Pl, &Pt);
        printf("GETRF_INCPIV N=%d NB=%d IB=%d : info %d/%d, LU rel.diff %.3e, IPIV mismatches %ld -> %s\n",
               N, NB, IB, info1, info2, e1, bad, (e1 < 1e-10 && bad == 0) ? "OK" : "MISMATCH");
        FREE_MAT(Al); FREE_MAT(At); FREE_MAT(Ll); FREE_MAT(Lt); FREE_MAT(Pl); FREE_MAT(Pt);
    }
    cleanup_parsec(parsec, iparam);
    return 0;
}
