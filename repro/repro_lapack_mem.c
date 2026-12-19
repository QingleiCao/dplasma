/*
 * Review reproducer for ICLDisco/dplasma#178 (scratch, not part of the PR).
 * Distributed LAPACK-storage matrices (parsec_matrix_block_cyclic_lapack_init,
 * as the ScaLAPACK wrappers build them) with partial boundary tiles, compared
 * with the same computation on TILE storage:
 *   1. dgemm  C = A*B + C        (zgemm was already on the ddc scheme at base)
 *   2. dpotrf A = L*L^T (Lower)  (zpotrf was already on the ddc scheme at base)
 * Result: max|X_lapack - X_tile| / max|X_tile| on every rank, after copying the
 * LAPACK result to TILE storage with the same distribution (dlacpy, local).
 * usage: mpiexec -n 4 ./repro -P 2 -N 1000 -t 96 -c 4
 */
#include "common.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"

static int numroc(int n, int nb, int iproc, int nprocs)
{
    int nblocks = n / nb, r = (nblocks / nprocs) * nb, extra = nblocks % nprocs;
    if( iproc < extra ) r += nb;
    else if( iproc == extra ) r += n % nb;
    return r;
}

#define TILE_MAT(DC) \
    parsec_matrix_block_cyclic_t DC; \
    parsec_matrix_block_cyclic_init(&DC, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE, rank, NB, NB, N, N, 0, 0, N, N, P, Q, 1, 1, 0, 0); \
    DC.mat = parsec_data_allocate((size_t)DC.super.nb_local_tiles * DC.super.bsiz * sizeof(double)); \
    parsec_data_collection_set_key((parsec_data_collection_t*)&DC, #DC);

#define LAP_MAT(DC) \
    parsec_matrix_block_cyclic_t DC; \
    parsec_matrix_block_cyclic_lapack_init(&DC, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_LAPACK, rank, NB, NB, N, N, 0, 0, N, N, P, Q, 1, 1, 0, 0, mloc > 0 ? mloc : 1, nloc); \
    DC.mat = parsec_data_allocate((size_t)(mloc > 0 ? mloc : 1) * (nloc > 0 ? nloc : 1) * sizeof(double)); \
    parsec_data_collection_set_key((parsec_data_collection_t*)&DC, #DC);

#define FREE_MAT(DC) do { parsec_data_free(DC.mat); parsec_tiled_matrix_destroy((parsec_tiled_matrix_t*)&DC); } while(0)


/* recheck 2026-12-18: memory used by the LAPACK-storage dgemm itself */
static long proc_kb(const char *key) {
    FILE *f = fopen("/proc/self/status", "r"); char line[256]; long v = -1;
    while( f && fgets(line, sizeof(line), f) ) if( 0 == strncmp(line, key, strlen(key)) ) { sscanf(line + strlen(key), " %ld", &v); break; }
    if( f ) fclose(f);
    return v;
}
static void reset_hwm(void) { FILE *f = fopen("/proc/self/clear_refs", "w"); if( f ) { fputs("5", f); fclose(f); } }
static double compare(parsec_context_t *parsec, parsec_matrix_block_cyclic_t *lap,
                      parsec_matrix_block_cyclic_t *tile, int rank, int N, int NB, int P, int Q)
{
    TILE_MAT(W);
    dplasma_dlacpy(parsec, dplasmaUpperLower, (parsec_tiled_matrix_t*)lap, (parsec_tiled_matrix_t*)&W);
    double ref = dplasma_dlange(parsec, dplasmaMaxNorm, (parsec_tiled_matrix_t*)tile);
    dplasma_dgeadd(parsec, dplasmaNoTrans, -1.0, (parsec_tiled_matrix_t*)tile, 1.0, (parsec_tiled_matrix_t*)&W);
    double diff = dplasma_dlange(parsec, dplasmaMaxNorm, (parsec_tiled_matrix_t*)&W);
    FREE_MAT(W);
    return diff / ref;
}

int main(int argc, char **argv)
{
    int iparam[IPARAM_SIZEOF];
    iparam_default_facto(iparam);
    iparam_default_ibnbmb(iparam, 0, 96, 96);
    parsec_context_t *parsec = setup_parsec(argc, argv, iparam);
    PASTE_CODE_IPARAM_LOCALS(iparam);
    (void)MB; (void)check; (void)loud;

    int myrow = rank / Q, mycol = rank % Q;
    int mloc = numroc(N, NB, myrow, P), nloc = numroc(N, NB, mycol, Q);

    /* 1. GEMM */
    {
        LAP_MAT(Al); LAP_MAT(Bl); LAP_MAT(Cl);
        TILE_MAT(At); TILE_MAT(Bt); TILE_MAT(Ct);
        dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&Al, 11); dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&At, 11);
        dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&Bl, 12); dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&Bt, 12);
        dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&Cl, 13); dplasma_dplrnt(parsec, 0, (parsec_tiled_matrix_t*)&Ct, 13);
        double e0 = compare(parsec, &Cl, &Ct, rank, N, NB, P, Q);
        reset_hwm(); long rss0 = proc_kb("VmRSS:");
        double tg = MPI_Wtime();
        dplasma_dgemm(parsec, dplasmaNoTrans, dplasmaNoTrans, 1.0, (parsec_tiled_matrix_t*)&Al, (parsec_tiled_matrix_t*)&Bl, 1.0, (parsec_tiled_matrix_t*)&Cl);
        tg = MPI_Wtime() - tg;
        long hwm1 = proc_kb("VmHWM:");
        if( 0 == rank ) printf("MEM lapack-storage dgemm: RSS before %ld kB, peak during %ld kB, extra %ld kB (operands %ld kB)\n",
                               rss0, hwm1, hwm1 - rss0, (long)(3L*N*N*8/1024));
        if( 0 == rank ) printf("TIME lapack-storage dgemm %.4f s\n", tg);
        dplasma_dgemm(parsec, dplasmaNoTrans, dplasmaNoTrans, 1.0, (parsec_tiled_matrix_t*)&At, (parsec_tiled_matrix_t*)&Bt, 1.0, (parsec_tiled_matrix_t*)&Ct);
        double e1 = compare(parsec, &Cl, &Ct, rank, N, NB, P, Q);
        if( 0 == rank ) printf("GEMM   N=%d NB=%d PxQ=%dx%d : input rel.diff %.3e, result rel.diff %.3e -> %s\n",
                               N, NB, P, Q, e0, e1, (e0 == 0. && e1 < 1e-12) ? "OK" : "MISMATCH");
        FREE_MAT(Al); FREE_MAT(Bl); FREE_MAT(Cl); FREE_MAT(At); FREE_MAT(Bt); FREE_MAT(Ct);
    }
    /* 2. POTRF */
    {
        LAP_MAT(Al); TILE_MAT(At);
        dplasma_dplgsy(parsec, (double)N, dplasmaUpperLower, (parsec_tiled_matrix_t*)&Al, 21);
        dplasma_dplgsy(parsec, (double)N, dplasmaUpperLower, (parsec_tiled_matrix_t*)&At, 21);
        double tp = MPI_Wtime();
        int i1 = dplasma_dpotrf(parsec, dplasmaLower, (parsec_tiled_matrix_t*)&Al);
        tp = MPI_Wtime() - tp;
        if( 0 == rank ) printf("TIME lapack-storage dpotrf %.4f s\n", tp);
        int i2 = dplasma_dpotrf(parsec, dplasmaLower, (parsec_tiled_matrix_t*)&At);
        double e1 = compare(parsec, &Al, &At, rank, N, NB, P, Q);
        if( 0 == rank ) printf("POTRF  N=%d NB=%d PxQ=%dx%d : info %d/%d, result rel.diff %.3e -> %s\n",
                               N, NB, P, Q, i1, i2, e1, (i1 == 0 && i2 == 0 && e1 < 1e-12) ? "OK" : "MISMATCH");
        FREE_MAT(Al); FREE_MAT(At);
    }
    cleanup_parsec(parsec, iparam);
    return 0;
}
