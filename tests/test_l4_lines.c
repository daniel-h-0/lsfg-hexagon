/* SPDX-License-Identifier: GPL-3.0-or-later */

/* Where a pass of LSFG 4 reads its images (line_of): the forms it knows, and shaders made to keep it busy. */
#include "lsfg_npu_params_l4.c"

#include <stdio.h>
#include <unistd.h>

static lnp_node node[200000];
static pass p;
static int bad;
#define CHECK(c) do { if (!(c)) { printf("FAILED line %d: %s\n", __LINE__, #c); bad++; } } while (0)

static int add(int op, int a, int b) {
    lnp_node* n = &node[p.s.nnode];
    memset(n, 0, sizeof *n);
    n->op = (uint8_t)op; n->dt = DT_F32; n->a[0] = a; n->a[1] = b;
    return p.s.nnode++;
}
static int number(double v) { const int x = add(OP_CONST, 0, 0); node[x].fv = v; return x; }

int main(void) {
    alarm(20);   /* a search without a limit does not end */
    p.s.node = node;
    p.nin = 1; p.in[0] = 7;

    const int pixel = add(OP_GID, 0, 0), size = add(OP_SIZE, 0, 0);
    node[size].iv[0] = 7;
    const int at = add(OP_ADD, add(OP_MUL, number(2), add(OP_U2F, pixel, 0)), number(1.5));
    line l = line_of(&p, add(OP_DIV, at, add(OP_U2F, size, 0)));
    CHECK(l.ok && l.mul == 2 && l.axis == 0 && l.c == 1.5 && l.ref == 0 && l.flow < 0);

    int x = number(1);
    for (int i = 0; i < 6; i++) x = add(OP_ADD, x, x);     /* 127 steps */
    l = line_of(&p, x);
    CHECK(l.ok && l.c == 64);
    for (int i = 0; i < 60; i++) x = add(OP_ADD, x, x);
    CHECK(!line_of(&p, x).ok);
    x = number(1);
    for (int i = 0; i < 60; i++) x = add(OP_MUL, x, x);
    CHECK(!line_of(&p, x).ok);
    x = pixel;
    for (int i = 0; i < 150000; i++) x = add(i & 1 ? OP_NEG : OP_CVT, x, 0);   /* nor does it go this deep */
    CHECK(!line_of(&p, x).ok);
    printf("%d failed\n", bad);
    return bad != 0;
}
