/*
 * Copyright (c) 2011-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 *
 * @generated d Thu Dec 17 01:01:13 2026
 *
 */

#include "common.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
/* REPRO: reproducer for ICLDisco/dplasma#188 review, two GPU QRs of different tile
 * sizes in one process. Differences from testing_dgeqrf.c are marked REPRO. */
#include "parsec/mca/device/device_gpu.h"
#include "parsec/utils/zone_malloc.h"

static int repro_release = 1;
static parsec_taskpool_t *repro_tp1 = NULL; /* KEEP */

/* REPRO: print where each GPU execution stream's two workspaces sit in the zone. */
static void dump_workspaces(const char *tag)
{
    for(int did = 0; did < (int)parsec_nb_devices; did++) {
        if(!parsec_mca_device_is_gpu(did)) continue;
        parsec_device_gpu_module_t *gpu = (parsec_device_gpu_module_t*)parsec_mca_device_get(did);
        zone_malloc_t *z = gpu->memory;
        printf("REPRO [%s] device %d: zone unit %zu B, %d streams\n", tag, did, z->unit_size, (int)gpu->num_exec_streams);
        for(int s = 0; s < gpu->num_exec_streams; s++) {
            parsec_gpu_workspace_t *w = gpu->exec_stream[s]->workspace;
            if(NULL == w) { printf("REPRO [%s]   stream %d: no workspace\n", tag, s); continue; }
            printf("REPRO [%s]   stream %d: workspace[0] %p (unit %ld), workspace[1] %p (unit %ld), stack_head %d\n",
                   tag, s, w->workspace[0], (long)(((char*)w->workspace[0] - z->base) / (long)z->unit_size),
                   w->workspace[1], (long)(((char*)w->workspace[1] - z->base) / (long)z->unit_size), w->stack_head);
        }
    }
    fflush(stdout);
}

static int check_orthogonality(parsec_context_t *parsec, int loud,
                               parsec_tiled_matrix_t *Q);
static int check_factorization(parsec_context_t *parsec, int loud,
                               parsec_tiled_matrix_t *Aorig,
                               parsec_tiled_matrix_t *A,
                               parsec_tiled_matrix_t *Q);
static int check_solution( parsec_context_t *parsec, int loud,
                           parsec_tiled_matrix_t *dcA,
                           parsec_tiled_matrix_t *dcB,
                           parsec_tiled_matrix_t *dcX );
static void warmup_dgeqrf(int rank, int random_seed, parsec_context_t *parsec);

int main(int argc, char ** argv)
{
    parsec_context_t* parsec;
    int iparam[IPARAM_SIZEOF];
    int ret = 0;

    /* Set defaults for non argv iparams */
    iparam_default_facto(iparam);
    iparam_default_ibnbmb(iparam, 32, 200, 200);
    iparam[IPARAM_KP] = 4;
    iparam[IPARAM_KQ] = 1;
    iparam[IPARAM_LDA] = -'m';
    iparam[IPARAM_LDB] = -'m';

    /* Initialize PaRSEC */
    parsec = setup_parsec(argc, argv, iparam);
    PASTE_CODE_IPARAM_LOCALS(iparam);
    PASTE_CODE_FLOPS(FLOPS_DGEQRF, ((DagDouble_t)M, (DagDouble_t)N));

    LDA = max(M, LDA);
    LDB = max(M, LDB);

    warmup_dgeqrf(rank, random_seed, parsec);

    /* REPRO: optional first QR with its own tile size, then optionally release device memory. */
    repro_release = (NULL == getenv("REPRO_RELEASE")) ? 1 : atoi(getenv("REPRO_RELEASE"));
    int fNB = getenv("REPRO_FIRST_NB") ? atoi(getenv("REPRO_FIRST_NB")) : 0;
    int fIB = getenv("REPRO_FIRST_IB") ? atoi(getenv("REPRO_FIRST_IB")) : 32;
    int fN  = getenv("REPRO_FIRST_N")  ? atoi(getenv("REPRO_FIRST_N"))  : 3200;
    int fMT = (fNB > 0) ? (fN + fNB - 1) / fNB : 1;
    dump_workspaces("after warmup");
    PASTE_CODE_ALLOCATE_MATRIX(dcA1, fNB > 0,
        parsec_matrix_block_cyclic, (&dcA1, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                               rank, fNB, fNB, fN, fN, 0, 0,
                               fN, fN, P, nodes/P, KP, KQ, IP, JQ));
    PASTE_CODE_ALLOCATE_MATRIX(dcT1, fNB > 0,
        parsec_matrix_block_cyclic, (&dcT1, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                               rank, fIB, fNB, fMT*fIB, fN, 0, 0,
                               fMT*fIB, fN, P, nodes/P, KP, KQ, IP, JQ));
    if( fNB > 0 ) {
        dplasma_dpltmg( parsec, dplasmaMatrixRandom, (parsec_tiled_matrix_t *)&dcA1, random_seed + 1 );
        dplasma_dlaset( parsec, dplasmaUpperLower, 0., 0., (parsec_tiled_matrix_t *)&dcT1);
        /* KEEP: optionally keep the first QR taskpool until the end, as an application may. */
        if( getenv("REPRO_KEEP") && atoi(getenv("REPRO_KEEP")) ) {
            repro_tp1 = dplasma_dgeqrf_New( (parsec_tiled_matrix_t*)&dcA1, (parsec_tiled_matrix_t*)&dcT1 );
            parsec_context_add_taskpool( parsec, repro_tp1 );
            parsec_context_start( parsec );
            parsec_context_wait( parsec );
            printf("KEEP first QR taskpool kept alive\n");
        } else
            dplasma_dgeqrf( parsec, (parsec_tiled_matrix_t*)&dcA1, (parsec_tiled_matrix_t*)&dcT1 );
        printf("REPRO first QR done: N=%d NB=%d IB=%d, workspace request max(mb,nb)*ib*8 = %zu B\n",
               fN, fNB, fIB, (size_t)fNB * fIB * sizeof(double));
        dump_workspaces("after first QR");
        if( repro_release ) {
            parsec_devices_release_memory();
            printf("REPRO released device memory\n");
            dump_workspaces("after release");
        }
    }

    /* initializing matrix structure */
    PASTE_CODE_ALLOCATE_MATRIX(dcA, 1,
        parsec_matrix_block_cyclic, (&dcA, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                               rank, MB, NB, LDA, N, 0, 0,
                               M, N, P, nodes/P, KP, KQ, IP, JQ));
    PASTE_CODE_ALLOCATE_MATRIX(dcT, 1,
        parsec_matrix_block_cyclic, (&dcT, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                               rank, IB, NB, MT*IB, N, 0, 0,
                               MT*IB, N, P, nodes/P, KP, KQ, IP, JQ));

    int t;
    for(t = 0; t < nruns; t++) {
        /* matrix (re)generation */
        if(loud > 3) printf("+++ Generate matrices ... ");
        dplasma_dpltmg( parsec, matrix_init, (parsec_tiled_matrix_t *)&dcA, random_seed );
        dplasma_dlaset( parsec, dplasmaUpperLower, 0., 0., (parsec_tiled_matrix_t *)&dcT);
        if(loud > 3) printf("Done\n");

        if( repro_release ) parsec_devices_release_memory(); /* REPRO: optional */

        if(iparam[IPARAM_HNB] != iparam[IPARAM_NB])
        {
            SYNC_TIME_START();
            parsec_taskpool_t* PARSEC_dgeqrf = dplasma_dgeqrf_New( (parsec_tiled_matrix_t*)&dcA,
                                                                   (parsec_tiled_matrix_t*)&dcT );
            /* Set the recursive size */
            dplasma_dgeqrf_setrecursive( PARSEC_dgeqrf, iparam[IPARAM_HNB] );
            parsec_context_add_taskpool(parsec, PARSEC_dgeqrf);
            if( loud > 2 ) SYNC_TIME_PRINT(rank, ( "dgeqrf\tDAG created\n"));

            PASTE_CODE_PROGRESS_KERNEL(parsec, dgeqrf);
            dplasma_dgeqrf_Destruct( PARSEC_dgeqrf );

            parsec_taskpool_sync_ids(); /* recursive DAGs are not synchronous on ids */
        }
        else
        {
            PASTE_CODE_ENQUEUE_PROGRESS_DESTRUCT_KERNEL(parsec, dgeqrf,
                                      ((parsec_tiled_matrix_t*)&dcA,
                                      (parsec_tiled_matrix_t*)&dcT),
                                      dplasma_dgeqrf_Destruct( PARSEC_dgeqrf ));
        }
        parsec_devices_reset_load(parsec);

        /* REPRO */
        printf("REPRO main QR done: M=%d N=%d MB=%d NB=%d IB=%d, workspace request max(mb,nb)*ib*8 = %zu B\n",
               M, N, MB, NB, IB, (size_t)max(MB, NB) * IB * sizeof(double));
        dump_workspaces("after main QR");
    }

#if defined(PARSEC_SIM)
    {
        int largest_simulation_date = parsec_getsimulationdate( parsec );
        if ( rank == 0 ) {
            printf("dgeqrf simulation NP= %d NC= %d P= %d KP= %d MT= %d NT= %d : %d \n",
               iparam[IPARAM_NNODES],
                   iparam[IPARAM_NCORES],
                   iparam[IPARAM_P],
                   iparam[IPARAM_KP],
                   MT, NT,
                   largest_simulation_date);
        }
    }
#endif

    if( check ) {
        /* regenerate A0 from seed */
        PASTE_CODE_ALLOCATE_MATRIX(dcA0, check,
            parsec_matrix_block_cyclic, (&dcA0, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                                   rank, MB, NB, LDA, N, 0, 0,
                                   M, N, P, nodes/P, KP, KQ, IP, JQ));
        dplasma_dpltmg( parsec, matrix_init, (parsec_tiled_matrix_t *)&dcA0, random_seed );

        /* Check orthogonality */
        PASTE_CODE_ALLOCATE_MATRIX(dcQ, check,
        parsec_matrix_block_cyclic, (&dcQ, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                               rank, MB, NB, LDA, N, 0, 0,
                               M, N, P, nodes/P, KP, KQ, IP, JQ));

        /* Check the solution Ax=B*/
        PASTE_CODE_ALLOCATE_MATRIX(dcB, check,
            parsec_matrix_block_cyclic, (&dcB, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                                   rank, MB, NB, LDB, NRHS, 0, 0,
                                   M, NRHS, P, nodes/P, KP, KQ, IP, JQ));
        PASTE_CODE_ALLOCATE_MATRIX(dcX, check,
            parsec_matrix_block_cyclic, (&dcX, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                                   rank, MB, NB, LDB, NRHS, 0, 0,
                                   M, NRHS, P, nodes/P, KP, KQ, IP, JQ));
        if (M >= N) {
            if(loud > 2) printf("+++ Generate the Q ...");
            dplasma_dorgqr( parsec,
                            (parsec_tiled_matrix_t *)&dcA,
                            (parsec_tiled_matrix_t *)&dcT,
                            (parsec_tiled_matrix_t *)&dcQ);
            if(loud > 2) printf("Done\n");

            if(loud > 2) printf("+++ Solve the system ...");
            dplasma_dplrnt( parsec, 0, (parsec_tiled_matrix_t *)&dcX, 2354);
            dplasma_dlacpy( parsec, dplasmaUpperLower,
                            (parsec_tiled_matrix_t *)&dcX,
                            (parsec_tiled_matrix_t *)&dcB );
            dplasma_dgeqrs( parsec,
                            (parsec_tiled_matrix_t *)&dcA,
                            (parsec_tiled_matrix_t *)&dcT,
                            (parsec_tiled_matrix_t *)&dcX );
            if(loud > 2) printf("Done\n");

            /* Check the orthogonality, factorization and the solution */
            ret |= check_orthogonality( parsec, (rank == 0) ? loud : 0,
                                        (parsec_tiled_matrix_t *)&dcQ);
            ret |= check_factorization( parsec, (rank == 0) ? loud : 0,
                                        (parsec_tiled_matrix_t *)&dcA0,
                                        (parsec_tiled_matrix_t *)&dcA,
                                        (parsec_tiled_matrix_t *)&dcQ );
            ret |= check_solution( parsec, (rank == 0) ? loud : 0,
                                   (parsec_tiled_matrix_t *)&dcA0,
                                   (parsec_tiled_matrix_t *)&dcB,
                                   (parsec_tiled_matrix_t *)&dcX );

        } else {
            printf("Check cannot be performed when N > M\n");
        }

        parsec_data_free(dcA0.mat);
        parsec_data_free(dcQ.mat);
        parsec_data_free(dcB.mat);
        parsec_data_free(dcX.mat);
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcA0);
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcQ);
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcB);
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcX);
    }

    parsec_data_free(dcA.mat);
    parsec_data_free(dcT.mat);
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcA);
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcT);

    if( fNB > 0 ) { /* REPRO */
        if( NULL != repro_tp1 ) { printf("KEEP destroying first QR taskpool\n"); fflush(stdout);
            dplasma_dgeqrf_Destruct( repro_tp1 ); printf("KEEP first QR taskpool destroyed\n"); fflush(stdout); }
        parsec_data_free(dcA1.mat);
        parsec_data_free(dcT1.mat);
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcA1);
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcT1);
    }
    printf("REPRO result: %s\n", ret ? "FAILED" : "PASSED");

    cleanup_parsec(parsec, iparam);

    return ret;
}

/*-------------------------------------------------------------------
 * Check the orthogonality of Q
 */
static int check_orthogonality(parsec_context_t *parsec, int loud, parsec_tiled_matrix_t *Q)
{
    parsec_matrix_block_cyclic_t *twodQ = (parsec_matrix_block_cyclic_t *)Q;
    double normQ = 999999.0;
    double result;
    double eps = LAPACKE_dlamch_work('e');
    int info_ortho;
    int M = Q->m;
    int N = Q->n;
    int minMN = min(M, N);

    PASTE_CODE_ALLOCATE_MATRIX(Id, 1,
        parsec_matrix_block_cyclic, (&Id, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                               twodQ->grid.rank,
                               Q->mb, Q->nb, minMN, minMN, 0, 0,
                               minMN, minMN, twodQ->grid.rows, twodQ->grid.cols, twodQ->grid.krows, twodQ->grid.kcols, twodQ->grid.ip, twodQ->grid.jq));

    dplasma_dlaset( parsec, dplasmaUpperLower, 0., 1., (parsec_tiled_matrix_t *)&Id);

    /* Perform Id - Q'Q */
    if ( M >= N ) {
        dplasma_dsyrk( parsec, dplasmaUpper, dplasmaTrans,
                       1.0, Q, -1.0, (parsec_tiled_matrix_t*)&Id );
    } else {
        dplasma_dsyrk( parsec, dplasmaUpper, dplasmaNoTrans,
                       1.0, Q, -1.0, (parsec_tiled_matrix_t*)&Id );
    }

    normQ = dplasma_dlansy(parsec, dplasmaInfNorm, dplasmaUpper, (parsec_tiled_matrix_t*)&Id);

    result = normQ / (minMN * eps);
    if ( loud ) {
        printf("============\n");
        printf("Checking the orthogonality of Q \n");
        printf("||Id-Q'*Q||_oo / (N*eps) = %e \n", result);
    }

    if ( isnan(result) || isinf(result) || (result > 60.0) ) {
        if ( loud ) printf("-- Orthogonality is suspicious ! \n");
        info_ortho=1;
    }
    else {
        if ( loud ) printf("-- Orthogonality is CORRECT ! \n");
        info_ortho=0;
    }

    parsec_data_free(Id.mat);
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&Id);
    return info_ortho;
}

/*-------------------------------------------------------------------
 * Check the orthogonality of Q
 */
static int
check_factorization(parsec_context_t *parsec, int loud,
                    parsec_tiled_matrix_t *Aorig,
                    parsec_tiled_matrix_t *A,
                    parsec_tiled_matrix_t *Q)
{
    parsec_tiled_matrix_t *subA;
    parsec_matrix_block_cyclic_t *twodA = (parsec_matrix_block_cyclic_t *)A;
    double Anorm, Rnorm;
    double result;
    double eps = LAPACKE_dlamch_work('e');
    int info_factorization;
    int M = A->m;
    int N = A->n;
    int minMN = min(M, N);

    PASTE_CODE_ALLOCATE_MATRIX(Residual, 1,
        parsec_matrix_block_cyclic, (&Residual, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                               twodA->grid.rank,
                               A->mb, A->nb, M, N, 0, 0,
                               M, N, twodA->grid.rows, twodA->grid.cols, twodA->grid.krows, twodA->grid.kcols, twodA->grid.ip, twodA->grid.jq));

    PASTE_CODE_ALLOCATE_MATRIX(R, 1,
        parsec_matrix_block_cyclic, (&R, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                               twodA->grid.rank,
                               A->mb, A->nb, N, N, 0, 0,
                               N, N, twodA->grid.rows, twodA->grid.cols, twodA->grid.krows, twodA->grid.kcols, twodA->grid.ip, twodA->grid.jq));

    /* Copy the original A in Residual */
    dplasma_dlacpy( parsec, dplasmaUpperLower, Aorig, (parsec_tiled_matrix_t *)&Residual );

    /* Extract the R */
    dplasma_dlaset( parsec, dplasmaUpperLower, 0., 0., (parsec_tiled_matrix_t *)&R);

    subA = parsec_tiled_matrix_submatrix( A, 0, 0, N, N );
    dplasma_dlacpy( parsec, dplasmaUpper, subA, (parsec_tiled_matrix_t *)&R );
    free(subA);

    /* Perform Residual = Aorig - Q*R */
    dplasma_dgemm( parsec, dplasmaNoTrans, dplasmaNoTrans,
                   -1.0, Q, (parsec_tiled_matrix_t *)&R,
                    1.0, (parsec_tiled_matrix_t *)&Residual);

    /* Free R */
    parsec_data_free(R.mat);
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&R);

    Rnorm = dplasma_dlange(parsec, dplasmaInfNorm, (parsec_tiled_matrix_t*)&Residual);
    Anorm = dplasma_dlange(parsec, dplasmaInfNorm, Aorig);

    result = Rnorm / ( Anorm * minMN * eps);

    if ( loud ) {
        printf("============\n");
        printf("Checking the QR Factorization \n");
        printf("-- ||A-QR||_oo/(||A||_oo.N.eps) = %e \n", result );
    }

    if ( isnan(result) || isinf(result) || (result > 60.0) ) {
        if ( loud ) printf("-- Factorization is suspicious ! \n");
        info_factorization = 1;
    }
    else {
        if ( loud ) printf("-- Factorization is CORRECT ! \n");
        info_factorization = 0;
    }

    parsec_data_free(Residual.mat);
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&Residual);
    return info_factorization;
}

static int check_solution( parsec_context_t *parsec, int loud,
                           parsec_tiled_matrix_t *dcA,
                           parsec_tiled_matrix_t *dcB,
                           parsec_tiled_matrix_t *dcX )
{
    parsec_tiled_matrix_t *subX;
    int info_solution;
    double Rnorm = 0.0;
    double Anorm = 0.0;
    double Bnorm = 0.0;
    double Xnorm, result;
    double eps = LAPACKE_dlamch_work('e');

    subX = parsec_tiled_matrix_submatrix( dcX, 0, 0, dcA->n, dcX->n );

    Anorm = dplasma_dlange(parsec, dplasmaInfNorm, dcA);
    Bnorm = dplasma_dlange(parsec, dplasmaInfNorm, dcB);
    Xnorm = dplasma_dlange(parsec, dplasmaInfNorm, subX);

    /* Compute A*x-b */
    dplasma_dgemm( parsec, dplasmaNoTrans, dplasmaNoTrans, 1.0, dcA, subX, -1.0, dcB);

    /* Compute A' * ( A*x - b ) */
    dplasma_dgemm( parsec, dplasmaTrans, dplasmaNoTrans,
                   1.0, dcA, dcB, 0., subX );

    Rnorm = dplasma_dlange( parsec, dplasmaInfNorm, subX );
    free(subX);

    result = Rnorm / ( ( Anorm * Xnorm + Bnorm ) * dcA->n * eps ) ;

    if ( loud > 2 ) {
        printf("============\n");
        printf("Checking the Residual of the solution \n");
        if ( loud > 3 )
            printf( "-- ||A||_oo = %e, ||X||_oo = %e, ||B||_oo= %e, ||A X - B||_oo = %e\n",
                    Anorm, Xnorm, Bnorm, Rnorm );

        printf("-- ||Ax-B||_oo/((||A||_oo||x||_oo+||B||_oo).N.eps) = %e \n", result);
    }

    if (  isnan(Xnorm) || isinf(Xnorm) || isnan(result) || isinf(result) || (result > 60.0) ) {
        if( loud ) printf("-- Solution is suspicious ! \n");
        info_solution = 1;
    }
    else{
        if( loud ) printf("-- Solution is CORRECT ! \n");
        info_solution = 0;
    }

    return info_solution;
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

static void warmup_dgeqrf(int rank, int random_seed, parsec_context_t *parsec)
{
    int IB = 32;
    int MB = 64;
    int NB = 64;
    int MT = 4;
    int NT = 4;
    int N = NB*NT;
    int M = MB*MT;
    int did;

    /* initializing matrix structure */
    PASTE_CODE_ALLOCATE_MATRIX(dcA, 1,
        parsec_matrix_block_cyclic, (&dcA, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                               rank, MB, NB, M, N, 0, 0,
                               M, N, 1, 1, 1, 1, 0, 0));
    dcA.super.super.rank_of = always_local_rank_of;
    dcA.super.super.rank_of_key = always_local_rank_of_key;
    PASTE_CODE_ALLOCATE_MATRIX(dcT, 1,
        parsec_matrix_block_cyclic, (&dcT, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                               rank, IB, NB, MT*IB, N, 0, 0,
                               MT*IB, N, 1, 1, 1, 1, 0, 0));
    dcT.super.super.rank_of = always_local_rank_of;
    dcT.super.super.rank_of_key = always_local_rank_of_key;

    dplasma_dpltmg( parsec, dplasmaMatrixRandom, (parsec_tiled_matrix_t *)&dcA, random_seed );
    dplasma_dlaset( parsec, dplasmaUpperLower, 0., 0., (parsec_tiled_matrix_t *)&dcT);
    parsec_taskpool_t *dgeqrf = dplasma_dgeqrf_New( (parsec_tiled_matrix_t*)&dcA, (parsec_tiled_matrix_t*)&dcT);
    dgeqrf->devices_index_mask = 1<<0; /* Only CPU ! */
    parsec_context_add_taskpool(parsec, dgeqrf);
    parsec_context_start(parsec);
    parsec_context_wait(parsec);
    dplasma_dgeqrf_Destruct(dgeqrf);

    /* We know that there is a GPU-enabled version of this operation, so warm it up if some device is enabled */
    for(did = 1; did < (int)parsec_nb_devices; did++) {
        if(!parsec_mca_device_is_gpu(did)) continue;
        for(int i = 0; i < MT; i++) {
            for(int j = 0; j < NT; j++) {
                parsec_data_t *dta = dcA.super.super.data_of(&dcA.super.super, i, j);
                parsec_advise_data_on_device( dta, did, PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE );
                dta = dcT.super.super.data_of(&dcT.super.super, i, j);
                parsec_advise_data_on_device( dta, did, PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE );
            }
        }
        dplasma_dpltmg( parsec, dplasmaMatrixRandom, (parsec_tiled_matrix_t *)&dcA, random_seed );
        dplasma_dlaset( parsec, dplasmaUpperLower, 0., 0., (parsec_tiled_matrix_t *)&dcT);
        dplasma_dgeqrf( parsec, (parsec_tiled_matrix_t*)&dcA, (parsec_tiled_matrix_t*)&dcT);
        parsec_devices_release_memory();
    }

    parsec_data_free(dcA.mat); dcA.mat = NULL;
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcA );
    parsec_data_free(dcT.mat); dcT.mat = NULL;
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcT );
    parsec_devices_reset_load(parsec);
}
