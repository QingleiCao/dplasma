/* Unit test of PaRSEC 98debcdef's info object array growth (parsec/class/info.c),
 * the path dplasma_gpu_stream_workspace() reaches through parsec_info_get(). */
#include "parsec/parsec_config.h"
#include "parsec/class/info.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
static void *cons(void *obj, void *user) { (void)obj; long *r = malloc(64); r[0] = (long)user; return r; }
int main(void) {
    parsec_info_t nfo;               PARSEC_OBJ_CONSTRUCT(&nfo, parsec_info_t);
    parsec_info_object_array_t dev;  PARSEC_OBJ_CONSTRUCT(&dev, parsec_info_object_array_t);
    parsec_info_object_array_init(&dev, &nfo, NULL);   /* as at device init: no info yet */
    /* QR 1 is created and runs on the device: its record is constructed. */
    int a = parsec_info_register(&nfo, "QR1", NULL, NULL, cons, (void*)1, NULL);
    long *ra = parsec_info_get(&dev, a);
    printf("QR1 iid %d record %p (tag %ld), array size %d\n", a, (void*)ra, ra[0], dev.known_infos);
    /* QR 1 is kept (not destroyed yet); QR 2 is created and runs on the same device. */
    int b = parsec_info_register(&nfo, "QR2", NULL, NULL, cons, (void*)2, NULL);
    long *rb = parsec_info_get(&dev, b);
    printf("QR2 iid %d record %p (tag %ld), array size %d\n", b, (void*)rb, rb[0], dev.known_infos);
    long *ra2 = parsec_info_get(&dev, a);
    printf("QR1 record read again: %p -> %s\n", (void*)ra2, ra2 == ra ? "unchanged" : "CORRUPTED (low byte cleared)");
    return ra2 == ra ? 0 : 1;
}
