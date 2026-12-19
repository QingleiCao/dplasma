/*
 * Review reproducer for ICLDisco/dplasma#178 (scratch, not part of the PR).
 * dplasma_dger (zgeru in z) with A tiles MB x NB, MB != NB, single process:
 *   A = 0;  A += alpha * x * y^T;  check every element against alpha*x_i*y_j.
 * X: vector of M with tiles of MB; Y: vector of N with tiles of NB.
 * usage: ./repro_ger -M 256 -N 256 --MB 32 -t 64
 */
#include "common.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/vector_two_dim_cyclic.h"

int main(int argc, char **argv)
{
    int iparam[IPARAM_SIZEOF];
    iparam_default_facto(iparam);
    iparam_default_ibnbmb(iparam, 0, 64, 32);
    parsec_context_t *parsec = setup_parsec(argc, argv, iparam);
    PASTE_CODE_IPARAM_LOCALS(iparam);
    (void)check; (void)loud; (void)P; (void)Q; (void)IB; (void)LDA;
    double alpha = 0.5;

    parsec_matrix_block_cyclic_t A;
    parsec_matrix_block_cyclic_init(&A, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE, rank, MB, NB, M, N, 0, 0, M, N, 1, 1, 1, 1, 0, 0);
    A.mat = parsec_data_allocate((size_t)A.super.nb_local_tiles * A.super.bsiz * sizeof(double));
    parsec_data_collection_set_key((parsec_data_collection_t*)&A, "A");
    parsec_vector_two_dim_cyclic_t X, Y;
    parsec_vector_two_dim_cyclic_init(&X, PARSEC_MATRIX_DOUBLE, PARSEC_VECTOR_DISTRIB_DIAG, rank, MB, M, 0, M, 1, 1);
    X.mat = parsec_data_allocate((size_t)X.super.nb_local_tiles * X.super.bsiz * sizeof(double));
    parsec_data_collection_set_key((parsec_data_collection_t*)&X, "X");
    parsec_vector_two_dim_cyclic_init(&Y, PARSEC_MATRIX_DOUBLE, PARSEC_VECTOR_DISTRIB_DIAG, rank, NB, N, 0, N, 1, 1);
    Y.mat = parsec_data_allocate((size_t)Y.super.nb_local_tiles * Y.super.bsiz * sizeof(double));
    parsec_data_collection_set_key((parsec_data_collection_t*)&Y, "Y");
    double *x = (double*)X.mat, *y = (double*)Y.mat;   /* single rank: contiguous */
    for(int i = 0; i < M; i++) x[i] = 1.0 + i;
    for(int j = 0; j < N; j++) y[j] = 1000.0 + j;

    dplasma_dlaset(parsec, dplasmaUpperLower, 0., 0., (parsec_tiled_matrix_t*)&A);
    dplasma_dger(parsec, alpha, (parsec_tiled_matrix_t*)&X, (parsec_tiled_matrix_t*)&Y, (parsec_tiled_matrix_t*)&A);

    long bad = 0; double maxerr = 0.;
    for(int n = 0; n < A.super.nt; n++) for(int m = 0; m < A.super.mt; m++) {
        parsec_data_t *d = A.super.super.data_of(&A.super.super, m, n);
        double *t = (double*)parsec_data_copy_get_ptr(parsec_data_get_copy(d, 0));
        int mm = (m == A.super.mt-1) ? M - m*MB : MB, nn = (n == A.super.nt-1) ? N - n*NB : NB;
        for(int j = 0; j < nn; j++) for(int i = 0; i < mm; i++) {
            double ref = alpha * x[m*MB+i] * y[n*NB+j], v = t[i + j*MB];
            double e = fabs(v - ref) / fabs(ref);
            if( e > 1e-15 ) bad++;
            if( e > maxerr ) maxerr = e;
        }
    }
    printf("GER M=%d N=%d MB=%d NB=%d : wrong elements %ld of %ld, max rel.err %.3e -> %s\n",
           M, N, MB, NB, bad, (long)M*N, maxerr, bad ? "MISMATCH" : "OK");
    parsec_data_free(A.mat); parsec_tiled_matrix_destroy((parsec_tiled_matrix_t*)&A);
    parsec_data_free(X.mat); parsec_tiled_matrix_destroy((parsec_tiled_matrix_t*)&X);
    parsec_data_free(Y.mat); parsec_tiled_matrix_destroy((parsec_tiled_matrix_t*)&Y);
    cleanup_parsec(parsec, iparam);
    return 0;
}
