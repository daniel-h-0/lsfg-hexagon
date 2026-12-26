/* SPDX-License-Identifier: GPL-3.0-or-later */

/* The shader evaluator (lsfg_npu_params_spv.c) on a small module made here: a branch whose condition is known, in which one image store
 * stands, and a second store after the merge. When the branch returns, the second store does not run: the module must be refused, not
 * evaluated as if both ran. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "lsfg_npu_params_int.h"

static uint32_t words[256];
static size_t nwords;
static void put(const uint32_t *a, size_t n) {   /* a[0]: the opcode */
    words[nwords] = (uint32_t)n << 16 | a[0];
    memcpy(&words[nwords + 1], a + 1, 4 * (n - 1));
    nwords += n;
}
#define OP(...) put((const uint32_t[]){__VA_ARGS__}, sizeof((const uint32_t[]){__VA_ARGS__}) / 4)
enum { MAIN = 2, ID, IMG, VOID, FN, F32, U32, V4, UV2, UV3, IMAGE, PTR_IMG, PTR_ID, BOOL, TRUE, FALSE, ONE, ZERO, ONES, ZEROS, L0, L1, L2, ID3, XY, DST, BOUND };

static int analyse(int cond, int returns, lnp_spv *s, char *why, size_t n) {
    static const uint32_t head[5] = {0x07230203, 0x10300, 0, BOUND, 0};
    memcpy(words, head, sizeof head);
    nwords = 5;
    OP(15, 5, MAIN, 0x6e69616d, 0, ID);                                 /* OpEntryPoint GLCompute "main" */
    OP(71, ID, 11, 28); OP(71, IMG, 33, 2);                             /* GlobalInvocationId; binding 2 */
    OP(19, VOID); OP(33, FN, VOID); OP(22, F32, 32); OP(21, U32, 32, 0);
    OP(23, V4, F32, 4); OP(23, UV2, U32, 2); OP(23, UV3, U32, 3);
    OP(25, IMAGE, F32, 1, 0, 0, 0, 2, 0);
    OP(32, PTR_IMG, 0, IMAGE); OP(32, PTR_ID, 1, UV3);
    OP(59, PTR_IMG, IMG, 0); OP(59, PTR_ID, ID, 1);
    OP(20, BOOL); OP(41, BOOL, TRUE); OP(42, BOOL, FALSE);
    OP(43, F32, ONE, 0x3f800000); OP(43, F32, ZERO, 0);
    OP(44, V4, ONES, ONE, ONE, ONE, ONE); OP(44, V4, ZEROS, ZERO, ZERO, ZERO, ZERO);
    OP(54, VOID, MAIN, 0, FN);
    OP(248, L0);
    OP(61, UV3, ID3, ID); OP(79, UV2, XY, ID3, ID3, 0, 1); OP(61, IMAGE, DST, IMG);
    OP(247, L2, 0); OP(250, (uint32_t)cond, L1, L2);
    OP(248, L1);
    if (cond == TRUE) OP(99, DST, XY, ONES);
    if (returns) OP(253); else OP(249, L2);
    OP(248, L2);
    OP(99, DST, XY, ZEROS);
    OP(253); OP(56);
    lnp_err e = {why, n};
    memset(s, 0, sizeof *s);
    return lnp_spv_analyse((const uint8_t *)words, 4 * nwords, NULL, 0, 0, s, &e);
}

int main(void) {
    lnp_spv s;
    char why[200] = "";
    assert(analyse(TRUE, 0, &s, why, sizeof why) == 0 && s.nstore == 2);     /* both stores run */
    lnp_spv_free(&s);
    assert(analyse(FALSE, 1, &s, why, sizeof why) == 0 && s.nstore == 1);    /* the return is in the branch not taken */
    lnp_spv_free(&s);
    assert(analyse(TRUE, 1, &s, why, sizeof why) != 0 && strstr(why, "returns early"));
    puts("PASS");
    return 0;
}
