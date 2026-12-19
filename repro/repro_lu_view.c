/*
 * Review reproducer for ICLDisco/dplasma#178 (scratch, not part of the PR).
 * Same as repro_lu.c, but the LAPACK matrix is a VIEW that ends in the middle of
 * a tile of an ALIGNED storage: storage NS x NS with NS = ceil(N/NB)*NB (no
 * partial tile in the storage), view = submatrix(0, 0, N, N). The partial last
 * tile row/column exists only in the view, so a PaRSEC-side boundary datatype
 * (ICLDisco/parsec#919) cannot describe it.
 *   1. dgetrf_1d on the view vs on a TILE copy of it
 *   1b. dlaswp on a view with the TILE-run pivots
 * Also checks that the storage outside the view is unchanged.
 * usage: ./repro_lu_view -N 378 -t 19 -c 4
 */
#include "common.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"

#define TILE_MAT(DC, TYPE, mb, nb, m, n) \
    parsec_matrix_block_cyclic_t DC; \
    parsec_matrix_block_cyclic_init(&DC, TYPE, PARSEC_MATRIX_TILE, rank, mb, nb, m, n, 0, 0, m, n, 1, 1, 1, 1, 0, 0); \
    DC.mat = parsec_data_allocate((size_t)DC.super.nb_local_tiles * DC.super.bsiz * parsec_datadist_getsizeoftype(TYPE)); \
    parsec_data_collection_set_key((parsec_data_collection_t*)&DC, #DC);

#define LAP_MAT(DC, NS) \
    parsec_matrix_block_cyclic_t DC; \
    parsec_matrix_block_cyclic_lapack_init(&DC, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_LAPACK, rank, NB, NB, NS, NS, 0, 0, NS, NS, 1, 1, 1, 1, 0, 0, NS, NS); \
    DC.mat = parsec_data_allocate((size_t)(NS) * (NS) * sizeof(double)); \
    parsec_data_collection_set_key((parsec_data_collection_t*)&DC, #DC);

#define FREE_MAT(DC) do { parsec_data_free(DC.mat); parsec_tiled_matrix_destroy((parsec_tiled_matrix_t*)&DC); } while(0)

static double compare(parsec_context_t *parsec, parsec_tiled_matrix_t *lap,
                      parsec_matrix_block_cyclic_t *tile, int rank, int N, int NB)
{
    TILE_MAT(W, PARSEC_MATRIX_DOUBLE, NB, NB, N, N);
    dplasma_dlacpy(parsec, dplasmaUpperLower, lap, (parsec_tiled_matrix_t*)&W);
    double ref = dplasma_dlange(parsec, dplasmaMaxNorm, (parsec_tiled_matrix_t*)tile);
    dplasma_dgeadd(parsec, dplasmaNoTrans, -1.0, (parsec_tiled_matrix_t*)tile, 1.0, (parsec_tiled_matrix_t*)&W);
    double diff = dplasma_dlange(parsec, dplasmaMaxNorm, (parsec_tiled_matrix_t*)&W);
    FREE_MAT(W);
    return diff / ref;
}

/* number of entries outside the leading N x N block that differ from the saved copy */
static long outside_changed(const double *a, const double *saved, int NS, int N)
{
    long bad = 0;
    for(int j = 0; j < NS; j++)
        for(int i = 0; i < NS; i++)
            if( (i >= N || j >= N) && a[(size_t)j*NS + i] != saved[(size_t)j*NS + i] ) bad++;
    return bad;
}

int main(int argc, char **argv)
{
    int iparam[IPARAM_SIZEOF];
    iparam_default_facto(iparam);
    iparam_default_ibnbmb(iparam, 7, 19, 19);
    parsec_context_t *parsec = setup_parsec(argc, argv, iparam);
    PASTE_CODE_IPARAM_LOCALS(iparam);
    (void)MB; (void)check; (void)loud; (void)P; (void)Q; (void)IB; (void)MT; (void)NT;
    const int NS = ((N + NB - 1) / NB) * NB;
    size_t bytes = (size_t)NS * NS * sizeof(double);
    double *saved = malloc(bytes);
    int info1, info2;

    /* 1. GETRF_1D on the view */
    {
        LAP_MAT(Al, NS); TILE_MAT(At, PARSEC_MATRIX_DOUBLE, NB, NB, N, N);
        TILE_MAT(Pl, PARSEC_MATRIX_INTEGER, 1, NB, 1, N);
        TILE_MAT(Pt, PARSEC_MATRIX_INTEGER, 1, NB, 1, N);
        dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&Al, 31);
        parsec_tiled_matrix_t *Av = parsec_tiled_matrix_submatrix((parsec_tiled_matrix_t*)&Al, 0, 0, N, N);
        dplasma_dlacpy(parsec, dplasmaUpperLower, Av, (parsec_tiled_matrix_t*)&At);
        memcpy(saved, Al.mat, bytes);
        double e0 = compare(parsec, Av, &At, rank, N, NB);
        info1 = dplasma_dgetrf_1d(parsec, Av, (parsec_tiled_matrix_t*)&Pl);
        info2 = dplasma_dgetrf_1d(parsec, (parsec_tiled_matrix_t*)&At, (parsec_tiled_matrix_t*)&Pt);
        double e1 = compare(parsec, Av, &At, rank, N, NB);
        long out = outside_changed(Al.mat, saved, NS, N);
        printf("VIEW GETRF_1D N=%d (storage %d) NB=%d : info %d/%d, input diff %.1e, LU rel.diff %.3e, outside-view changed %ld -> %s\n",
               N, NS, NB, info1, info2, e0, e1, out, (e0 == 0. && e1 < 1e-10 && out == 0) ? "OK" : "MISMATCH");
        /* 1b. LASWP on a fresh view with the pivots of the TILE run */
        {
            LAP_MAT(Bl, NS); TILE_MAT(Bt, PARSEC_MATRIX_DOUBLE, NB, NB, N, N);
            dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&Bl, 51);
            parsec_tiled_matrix_t *Bv = parsec_tiled_matrix_submatrix((parsec_tiled_matrix_t*)&Bl, 0, 0, N, N);
            dplasma_dlacpy(parsec, dplasmaUpperLower, Bv, (parsec_tiled_matrix_t*)&Bt);
            memcpy(saved, Bl.mat, bytes);
            dplasma_dlaswp(parsec, Bv, (parsec_tiled_matrix_t*)&Pt, 1);
            dplasma_dlaswp(parsec, (parsec_tiled_matrix_t*)&Bt, (parsec_tiled_matrix_t*)&Pt, 1);
            double e2 = compare(parsec, Bv, &Bt, rank, N, NB);
            long out2 = outside_changed(Bl.mat, saved, NS, N);
            printf("VIEW LASWP    N=%d (storage %d) NB=%d : rel.diff %.3e, outside-view changed %ld -> %s\n",
                   N, NS, NB, e2, out2, (e2 == 0. && out2 == 0) ? "OK" : "MISMATCH");
            free(Bv); FREE_MAT(Bl); FREE_MAT(Bt);
        }
        free(Av); FREE_MAT(Al); FREE_MAT(At); FREE_MAT(Pl); FREE_MAT(Pt);
    }
    free(saved);
    cleanup_parsec(parsec, iparam);
    return 0;
}
