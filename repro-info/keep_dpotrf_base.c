/*
 * Copyright (c) 2009-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 *
 * @generated d Thu Dec 17 01:01:13 2026
 *
 */

#include "common.h"
#include "flops.h"
#include "dplasmaaux.h"
#include "parsec/data_dist/matrix/sym_two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"

static void warmup_dpotrf(int rank, dplasma_enum_t uplo, int random_seed, parsec_context_t *parsec);

int main(int argc, char ** argv)
{
    parsec_context_t* parsec;
    int iparam[IPARAM_SIZEOF];
    int info = 0;
    int ret = 0;

    /* Set defaults for non argv iparams */
    iparam_default_facto(iparam);
    iparam_default_ibnbmb(iparam, 0, 180, 180);

    /* Initialize PaRSEC */
    parsec = setup_parsec(argc, argv, iparam);
    PASTE_CODE_IPARAM_LOCALS(iparam);
    PASTE_CODE_FLOPS(FLOPS_DPOTRF, ((DagDouble_t)N));

    /* initializing matrix structure */
    LDA = dplasma_imax( LDA, N );
    LDB = dplasma_imax( LDB, N );
    KP = 1;
    KQ = 1;

    warmup_dpotrf(rank, uplo, random_seed, parsec);

    PASTE_CODE_ALLOCATE_MATRIX(dcA, 1,
        parsec_matrix_sym_block_cyclic, (&dcA, PARSEC_MATRIX_DOUBLE,
                                   rank, MB, NB, LDA, N, 0, 0,
                                   N, N, P, nodes/P, uplo));

    /* Advice data on device */
#if defined(DPLASMA_HAVE_CUDA) || defined(DPLASMA_HAVE_HIP)
    dplasma_advise_data_on_device(parsec, uplo, (parsec_tiled_matrix_t*)&dcA,
            (parsec_tiled_matrix_unary_op_t)dplasma_advise_data_on_device_ops_2D, NULL);
#endif

    /* KEEP: a first potrf taskpool on its own matrix, run and kept alive until the end. */
    parsec_taskpool_t *keep_tp = NULL; int keep_info = 0;
    PASTE_CODE_ALLOCATE_MATRIX(dcA0, getenv("KEEP") && atoi(getenv("KEEP")),
        parsec_matrix_sym_block_cyclic, (&dcA0, PARSEC_MATRIX_DOUBLE,
                                   rank, MB, NB, LDA, N, 0, 0,
                                   N, N, P, nodes/P, uplo));
    if( getenv("KEEP") && atoi(getenv("KEEP")) ) {
        dplasma_dplgsy( parsec, (double)(N), uplo, (parsec_tiled_matrix_t *)&dcA0, random_seed + 1);
        keep_tp = dplasma_dpotrf_New( uplo, (parsec_tiled_matrix_t*)&dcA0, &keep_info );
        parsec_context_add_taskpool(parsec, keep_tp);
        parsec_context_start(parsec);
        parsec_context_wait(parsec);
        printf("KEEP first potrf taskpool kept alive (info %d)\n", keep_info);
    }
    int t;
    for(t = 0; t < nruns; t++) {
        /* matrix (re)generation */
        if(loud > 3) printf("+++ Generate matrices ... ");
        dplasma_dplgsy( parsec, (double)(N), uplo,
                        (parsec_tiled_matrix_t *)&dcA, random_seed);
        if(loud > 3) printf("Done\n");

        parsec_devices_release_memory();

        if((iparam[IPARAM_HNB] != iparam[IPARAM_NB]) || (iparam[IPARAM_HMB] != iparam[IPARAM_MB]))
        {

            SYNC_TIME_START();
            parsec_taskpool_t* PARSEC_dpotrf = dplasma_dpotrf_New( uplo, (parsec_tiled_matrix_t*)&dcA, &info );
            /* Set the recursive size */
            dplasma_dpotrf_setrecursive( PARSEC_dpotrf, iparam[IPARAM_HMB] );
            parsec_context_add_taskpool(parsec, PARSEC_dpotrf);
            if( loud > 2 ) SYNC_TIME_PRINT(rank, ( "dpotrf\tDAG created\n"));

            PASTE_CODE_PROGRESS_KERNEL(parsec, dpotrf);
            dplasma_dpotrf_Destruct( PARSEC_dpotrf );

            parsec_taskpool_sync_ids(); /* recursive DAGs are not synchronous on ids */

        }
        else
        {
            PASTE_CODE_ENQUEUE_PROGRESS_DESTRUCT_KERNEL(parsec, dpotrf,
                                      ( uplo, (parsec_tiled_matrix_t*)&dcA, &info),
                                      dplasma_dpotrf_Destruct( PARSEC_dpotrf ));
        }
        parsec_devices_reset_load(parsec);

    }

    if( 0 == rank && info != 0 ) {
        printf("-- Factorization is suspicious (info = %d) ! \n", info);
        ret |= 1;
    }
    if( !info && check ) {
        /* Check the factorization */
        PASTE_CODE_ALLOCATE_MATRIX(dcA0, check,
            parsec_matrix_sym_block_cyclic, (&dcA0, PARSEC_MATRIX_DOUBLE,
                                       rank, MB, NB, LDA, N, 0, 0,
                                       N, N, P, nodes/P, uplo));
        dplasma_dplgsy( parsec, (double)(N), uplo,
                        (parsec_tiled_matrix_t *)&dcA0, random_seed);

        ret |= check_dpotrf( parsec, (rank == 0) ? loud : 0, uplo,
                             (parsec_tiled_matrix_t *)&dcA,
                             (parsec_tiled_matrix_t *)&dcA0);

        /* Check the solution */
        PASTE_CODE_ALLOCATE_MATRIX(dcB, check,
            parsec_matrix_block_cyclic, (&dcB, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                                   rank, MB, NB, LDB, NRHS, 0, 0,
                                   N, NRHS, P, nodes/P, KP, KQ, IP, JQ));
        dplasma_dplrnt( parsec, 0, (parsec_tiled_matrix_t *)&dcB, random_seed+1);

        PASTE_CODE_ALLOCATE_MATRIX(dcX, check,
            parsec_matrix_block_cyclic, (&dcX, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                                   rank, MB, NB, LDB, NRHS, 0, 0,
                                   N, NRHS, P, nodes/P, KP, KQ, IP, JQ));
        dplasma_dlacpy( parsec, dplasmaUpperLower,
                        (parsec_tiled_matrix_t *)&dcB, (parsec_tiled_matrix_t *)&dcX );

        dplasma_dpotrs(parsec, uplo,
                       (parsec_tiled_matrix_t *)&dcA,
                       (parsec_tiled_matrix_t *)&dcX );

        ret |= check_daxmb( parsec, (rank == 0) ? loud : 0, uplo,
                            (parsec_tiled_matrix_t *)&dcA0,
                            (parsec_tiled_matrix_t *)&dcB,
                            (parsec_tiled_matrix_t *)&dcX);

        /* Cleanup */
        parsec_data_free(dcA0.mat); dcA0.mat = NULL;
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcA0 );
        parsec_data_free(dcB.mat); dcB.mat = NULL;
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcB );
        parsec_data_free(dcX.mat); dcX.mat = NULL;
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcX );
    }

    if( NULL != keep_tp ) { printf("KEEP destroying first potrf taskpool\n"); fflush(stdout);
        dplasma_dpotrf_Destruct( keep_tp ); printf("KEEP first potrf taskpool destroyed\n"); fflush(stdout);
        parsec_data_free(dcA0.mat); parsec_tiled_matrix_destroy((parsec_tiled_matrix_t*)&dcA0); }
    parsec_data_free(dcA.mat); dcA.mat = NULL;
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcA);

    cleanup_parsec(parsec, iparam);
    return ret;
}

static uint32_t always_local_rank_of(parsec_data_collection_t * desc, ...)
{
    return desc->myrank;
}

static uint32_t always_local_rank_of_key(parsec_data_collection_t * desc, parsec_data_key_t key)
{
    (void)key;
    return desc->myrank;
}

static void warmup_dpotrf(int rank, dplasma_enum_t uplo, int random_seed, parsec_context_t *parsec)
{
    int MB = 64;
    int NB = 64;
    int MT = 4;
    int NT = 4;
    int N = NB*NT;
    int M = MB*MT;
    int did;
    int info;

    PASTE_CODE_ALLOCATE_MATRIX(dcA, 1,
        parsec_matrix_sym_block_cyclic, (&dcA, PARSEC_MATRIX_DOUBLE,
                                   rank, MB, NB, M, N, 0, 0,
                                   M, N, 1, 1, uplo));
    dcA.super.super.rank_of = always_local_rank_of;
    dcA.super.super.rank_of_key = always_local_rank_of_key;

    /* Do the CPU warmup first */
    dplasma_dplgsy(parsec, (double)(N), uplo, &dcA.super, random_seed);
    parsec_taskpool_t *dpotrf = dplasma_dpotrf_New(uplo, &dcA.super, &info );
    dpotrf->devices_index_mask = 1<<0; /* Only CPU ! */
    parsec_context_add_taskpool(parsec, dpotrf);
    parsec_context_start(parsec);
    parsec_context_wait(parsec);
    dplasma_dpotrf_Destruct(dpotrf);

    /* Now do the other devices, skipping RECURSIVE */
    /* We know that there is a GPU-enabled version of this operation, so warm it up if some device is enabled */
    for(did = 1; did < (int)parsec_nb_devices; did++) {
        if(!parsec_mca_device_is_gpu(did)) continue;
        if(PARSEC_MATRIX_LOWER == uplo) {
            for(int i = 0; i < MT; i++) {
                for(int j = 0; j <= i; j++) {
                    parsec_data_t *dta = dcA.super.super.data_of(&dcA.super.super, i, j);
                    parsec_advise_data_on_device( dta, did, PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE );
                }
            }
        } else {
            for(int i = 0; i < MT; i++) {
                for(int j = i; j < NT; j++) {
                    parsec_data_t *dta = dcA.super.super.data_of(&dcA.super.super, i, j);
                    parsec_advise_data_on_device( dta, did, PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE );
                }
            }
        }
        dplasma_dplgsy( parsec, (double)(N), uplo,
                        (parsec_tiled_matrix_t *)&dcA, random_seed);
        dplasma_dpotrf( parsec, uplo, &dcA.super );
        parsec_devices_release_memory();
    }

    parsec_data_free(dcA.mat); dcA.mat = NULL;
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcA );
}
