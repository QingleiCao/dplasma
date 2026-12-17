/* Print the cuSOLVER potrf workspace size (in elements) that each precision asks for,
 * for one n x n tile, lower and upper, on the visible GPU. Used for #3 (workspace precision). */
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 320;
    struct cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    cusolverDnHandle_t h; if (cusolverDnCreate(&h) != CUSOLVER_STATUS_SUCCESS) { printf("cusolverDnCreate failed\n"); return 1; }
    cublasFillMode_t f[2] = { CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER };
    const char *fn[2] = { "lower", "upper" };
    for (int i = 0; i < 2; i++) {
        int s = -1, d = -1, c = -1, z = -1;
        cusolverDnSpotrf_bufferSize(h, f[i], n, NULL, n, &s);
        cusolverDnDpotrf_bufferSize(h, f[i], n, NULL, n, &d);
        cusolverDnCpotrf_bufferSize(h, f[i], n, NULL, n, &c);
        cusolverDnZpotrf_bufferSize(h, f[i], n, NULL, n, &z);
        printf("%s n=%d %s: S=%d D=%d C=%d Z=%d\n", prop.name, n, fn[i], s, d, c, z);
    }
    cusolverDnDestroy(h); return 0;
}
