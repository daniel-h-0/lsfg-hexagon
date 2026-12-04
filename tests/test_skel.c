/* SPDX-License-Identifier: GPL-3.0-or-later */

/* Both ends of the remote interface against each other: what the app's end (host/lsfg_npu_rpc.c) packs is what the engine behind the DSP's end
 * (dsp/thorflow_skel.c) is given, and a call whose lengths do not fit its buffers never reaches it. */
#include "lsfg_npu_rpc.c"
#include "thorflow_skel.c"
#include <stdio.h>
static int bad, calls;
#define CHECK(c) do { if (!(c)) { printf("FAILED line %d: %s\n", __LINE__, #c); bad++; } } while (0)

static struct { uint64_t h; const void *p[4]; int n[8]; } got;   // what the engine was called with
int thorflow_open(const char *uri, remote_handle64 *h) { calls++; got.p[0] = uri; *h = 77; return 0; }
int thorflow_close(remote_handle64 h) { calls++; got.h = h; return 5; }
int thorflow_ping(remote_handle64 h, int x, int *y) { calls++; got.h = h; *y = x + 1; return 0; }
int thorflow_bufs(remote_handle64 h, const unsigned char *a, int aLen, unsigned char *b, int bLen, int touch, int64 *res, int resLen) {
    calls++; got.h = h; got.p[0] = a; got.p[1] = b; got.p[2] = res; got.n[0] = aLen; got.n[1] = bLen; got.n[2] = touch; got.n[3] = resLen; return 0;
}
int thorflow_fdop(remote_handle64 h, int op, int slot, int fd, int len, int arg, int64 *res, int resLen) {
    calls++; got.h = h; got.p[0] = res; got.n[0] = op; got.n[1] = slot; got.n[2] = fd; got.n[3] = len; got.n[4] = arg; got.n[5] = resLen; return 0;
}
int thorflow_bench(remote_handle64 h, int id, const int *args, int argsLen, int64 *res, int resLen) {
    calls++; got.h = h; got.p[0] = args; got.p[1] = res; got.n[0] = id; got.n[1] = argsLen; got.n[2] = resLen; return 9;
}
int thorflow_eopen(remote_handle64 h, const int *cfg, int cfgLen, const unsigned char *blob, int blobLen, int64 *info, int infoLen) {
    calls++; got.h = h; got.p[0] = cfg; got.p[1] = blob; got.p[2] = info; got.n[0] = cfgLen; got.n[1] = blobLen; got.n[2] = infoLen; return 0;
}
int thorflow_erun(remote_handle64 h, const unsigned char *inp, int inpLen, unsigned char *outp, int outpLen, int64 *stats, int statsLen) {
    calls++; got.h = h; got.p[0] = inp; got.p[1] = outp; got.p[2] = stats; got.n[0] = inpLen; got.n[1] = outpLen; got.n[2] = statsLen; return 0;
}
int thorflow_erun_fd(remote_handle64 h, int in_slot, int out_slot, int64 *stats, int statsLen) {
    calls++; got.h = h; got.p[0] = stats; got.n[0] = in_slot; got.n[1] = out_slot; got.n[2] = statsLen; return 0;
}
int thorflow_eclose(remote_handle64 h) { calls++; got.h = h; return 3; }
int thorflow_frun(remote_handle64 h, const unsigned char *inp, int inpLen, unsigned char *outp, int outpLen, const int *offs, int offsLen, int part,
                  int64 *stats, int statsLen) {
    calls++; got.h = h; got.p[0] = inp; got.p[1] = outp; got.p[2] = offs; got.p[3] = stats;
    got.n[0] = inpLen; got.n[1] = outpLen; got.n[2] = offsLen; got.n[3] = part; got.n[4] = statsLen; return 0;
}

static int invoke(uint64_t h, uint32_t sc, lsfg_npu_rpc_arg *a) { return thorflow_skel_handle_invoke(h, sc, (remote_arg *)a); }
static void set(remote_arg *a, void *p, size_t n) { a->buf.pv = p; a->buf.nLen = n; }

int main(void) {
    const lsfg_npu_rpc rpc = {.name = "the skeleton", .handle_invoke = invoke};
    int args[3] = {1, 2, 3}, cfg[12], offs[30]; int64_t res[16], st[32]; unsigned char blob[100], in[64], out[32];
    // the four calls the app makes
    CHECK(lsfg_npu_thorflow_bench(&rpc, 11, 12, args, 3, res, 16) == 9);
    CHECK(got.h == 11 && got.n[0] == 12 && got.n[1] == 3 && got.n[2] == 16 && got.p[0] == args && got.p[1] == res);
    CHECK(lsfg_npu_thorflow_eopen(&rpc, 12, cfg, 12, blob, 100, res, 12) == 0);
    CHECK(got.h == 12 && got.n[0] == 12 && got.n[1] == 100 && got.n[2] == 12 && got.p[0] == cfg && got.p[1] == blob && got.p[2] == res);
    CHECK(lsfg_npu_thorflow_frun(&rpc, 13, in, 64, out, 32, offs, 30, 0x30104, st, 32) == 0);
    CHECK(got.h == 13 && got.n[0] == 64 && got.n[1] == 32 && got.n[2] == 30 && got.n[3] == 0x30104 && got.n[4] == 32);
    CHECK(got.p[0] == in && got.p[1] == out && got.p[2] == offs && got.p[3] == st);
    CHECK(lsfg_npu_thorflow_eclose(&rpc, 14) == 3 && got.h == 14);
    CHECK(calls == 4);
    // what the system itself calls, and the rest of the interface
    remote_arg a[5]; int32_t v[6] = {5, 0, 0, 0, 0, 0}; char name[] = "name";
    set(&a[0], v, 4); set(&a[1], name, 5);
    CHECK(thorflow_skel_handle_invoke(0, CALL(0, 2, 0, 0, 1), a) == 0 && a[2].h64 == 77 && got.p[0] == name);
    a[0].h64 = 77;
    CHECK(thorflow_skel_handle_invoke(0, CALL(1, 0, 0, 1, 0), a) == 5 && got.h == 77);
    int y = 0; v[0] = 41; set(&a[0], v, 4); set(&a[1], &y, 4);
    CHECK(thorflow_skel_handle_invoke(9, CALL(2, 1, 1, 0, 0), a) == 0 && y == 42);
    v[0] = 64; v[1] = 32; v[2] = 2; v[3] = 2; set(&a[0], v, 16); set(&a[1], in, 64); set(&a[2], out, 32); set(&a[3], res, 16);
    CHECK(thorflow_skel_handle_invoke(9, CALL(3, 2, 2, 0, 0), a) == 0 && got.n[0] == 64 && got.n[1] == 32 && got.n[2] == 2 && got.n[3] == 2 && got.p[1] == out);
    v[0] = 0; v[1] = 1; v[2] = 2; v[3] = 3; v[4] = 4; v[5] = 4; set(&a[0], v, 24); set(&a[1], res, 32);
    CHECK(thorflow_skel_handle_invoke(9, CALL(4, 1, 1, 0, 0), a) == 0 && got.n[4] == 4 && got.n[5] == 4 && got.p[0] == res);
    v[0] = 64; v[1] = 32; v[2] = 4; set(&a[0], v, 12); set(&a[1], in, 64); set(&a[2], out, 32); set(&a[3], st, 32);
    CHECK(thorflow_skel_handle_invoke(9, CALL(7, 2, 2, 0, 0), a) == 0 && got.n[0] == 64 && got.n[1] == 32 && got.n[2] == 4 && got.p[2] == st);
    v[0] = 1; v[1] = 2; v[2] = 4; set(&a[0], v, 12); set(&a[1], st, 32);
    CHECK(thorflow_skel_handle_invoke(9, CALL(8, 1, 1, 0, 0), a) == 0 && got.n[0] == 1 && got.n[1] == 2 && got.n[2] == 4);
    CHECK(calls == 11);
    // refused before the engine is called: too short a buffer, a length beyond it or below 0, none at all, a name without its end, another shape, an unknown method
    v[0] = 12; v[1] = 3; v[2] = 16; set(&a[0], v, 12); set(&a[1], args, 12); set(&a[2], res, 128);
    CHECK(thorflow_skel_handle_invoke(9, CALL(5, 2, 1, 0, 0), a) == 9);   // (as it should be)
    calls = 0;
    set(&a[2], res, 127); CHECK(thorflow_skel_handle_invoke(9, CALL(5, 2, 1, 0, 0), a) == AEE_EBADPARM);
    set(&a[2], res, 128); set(&a[0], v, 8); CHECK(thorflow_skel_handle_invoke(9, CALL(5, 2, 1, 0, 0), a) == AEE_EBADPARM);
    set(&a[0], v, 12); v[1] = -1; CHECK(thorflow_skel_handle_invoke(9, CALL(5, 2, 1, 0, 0), a) == AEE_EBADPARM);
    v[1] = 0x40000001; CHECK(thorflow_skel_handle_invoke(9, CALL(5, 2, 1, 0, 0), a) == AEE_EBADPARM);   // (4 times it is 4, in 32 bits)
    v[1] = 3; set(&a[1], NULL, 12); CHECK(thorflow_skel_handle_invoke(9, CALL(5, 2, 1, 0, 0), a) == AEE_EBADPARM);
    v[0] = 4; set(&a[0], v, 4); set(&a[1], name, 5); CHECK(thorflow_skel_handle_invoke(0, CALL(0, 2, 0, 0, 1), a) == AEE_EBADPARM);
    CHECK(thorflow_skel_handle_invoke(9, CALL(5, 1, 1, 0, 0), a) == AEE_EUNSUPPORTED && thorflow_skel_handle_invoke(9, CALL(11, 0, 0, 0, 0), a) == AEE_EUNSUPPORTED);
    CHECK(thorflow_skel_handle_invoke(9, CALL(5, 2, 1, 0, 0), NULL) == AEE_EBADPARM);
    CHECK(calls == 0);
    printf("%d\n", bad);
    return bad != 0;
}
