/* SPDX-License-Identifier: GPL-3.0-or-later */

/* The four remote calls are marshalled as the interface compiler marshals them, and a PC without the vendor's library gets a reason and no crash. */
#include "lsfg_npu_rpc.c"
#include <stddef.h>
#include <stdio.h>
static int bad;
#define CHECK(c) do { if (!(c)) { printf("FAILED line %d: %s\n", __LINE__, #c); bad++; } } while (0)
static uint32_t got_scalars; static lsfg_npu_rpc_arg *got_args; static uint64_t got_h;
static int fake_invoke(uint64_t h, uint32_t sc, lsfg_npu_rpc_arg *a) { got_h = h; got_scalars = sc; got_args = a; return 0; }
static int fake_open(const char *uri, uint64_t *h) { (void)uri; *h = 77; return 0; }
static const uint32_t *prim(const lsfg_npu_rpc_call *c) { return (const uint32_t *)c->arg[0].buf.pv; }
int main(void) {
    CHECK(sizeof(lsfg_npu_rpc_arg) == 16);
    CHECK(offsetof(lsfg_npu_rpc_arg, buf.pv) == 0 && offsetof(lsfg_npu_rpc_arg, buf.nLen) == 8);
    CHECK(LSFG_NPU_RPC_SCALARS(0, 10, 3, 2, 0, 0) == 0x0a030200u);
    CHECK(LSFG_NPU_RPC_SCALARS(7, 31, 255, 255, 15, 15) == 0xffffffffu);
    lsfg_npu_rpc_call c;
    int args[3] = {1, 2, 3}; int64_t res[16]; int cfg[12]; unsigned char blob[100]; int64_t info[12];
    unsigned char in[64], out[32]; int offs[30]; int64_t st[32];
    // bench: prim {id, argsLen, resLen}; prim, args, res; 2 in, 1 out
    CHECK(lsfg_npu_rpc_pack_bench(&c, 12, args, 3, res, 16) == 0);
    CHECK(c.scalars == 0x05020100u && c.nargs == 3);
    CHECK(c.arg[0].buf.nLen == 12 && prim(&c)[0] == 12 && prim(&c)[1] == 3 && prim(&c)[2] == 16);
    CHECK(c.arg[1].buf.pv == (void *)args && c.arg[1].buf.nLen == 12);
    CHECK(c.arg[2].buf.pv == (void *)res && c.arg[2].buf.nLen == 128);
    CHECK(lsfg_npu_rpc_pack_bench(&c, 0, NULL, 0, res, 16) == 0 && c.arg[1].buf.pv == NULL && c.arg[1].buf.nLen == 0);
    // eopen: prim {cfgLen, blobLen, infoLen}; prim, cfg, blob, info; 3 in, 1 out
    CHECK(lsfg_npu_rpc_pack_eopen(&c, cfg, 12, blob, 100, info, 12) == 0);
    CHECK(c.scalars == 0x06030100u && c.nargs == 4);
    CHECK(c.arg[0].buf.nLen == 12 && prim(&c)[0] == 12 && prim(&c)[1] == 100 && prim(&c)[2] == 12);
    CHECK(c.arg[1].buf.pv == (void *)cfg && c.arg[1].buf.nLen == 48);
    CHECK(c.arg[2].buf.pv == (void *)blob && c.arg[2].buf.nLen == 100);
    CHECK(c.arg[3].buf.pv == (void *)info && c.arg[3].buf.nLen == 96);
    // eclose: no arguments at all
    CHECK(lsfg_npu_rpc_pack_eclose(&c) == 0 && c.scalars == 0x09000000u && c.nargs == 0);
    // frun: prim {inpLen, outpLen, offsLen, part, statsLen}; prim, inp, offs, outp, stats; 3 in, 2 out
    CHECK(lsfg_npu_rpc_pack_frun(&c, in, 64, out, 32, offs, 30, 0x30104, st, 32) == 0);
    CHECK(c.scalars == 0x0a030200u && c.nargs == 5);
    CHECK(c.arg[0].buf.nLen == 20);
    CHECK(prim(&c)[0] == 64 && prim(&c)[1] == 32 && prim(&c)[2] == 30 && prim(&c)[3] == 0x30104 && prim(&c)[4] == 32);
    CHECK(c.arg[1].buf.pv == (void *)in && c.arg[1].buf.nLen == 64);
    CHECK(c.arg[2].buf.pv == (void *)offs && c.arg[2].buf.nLen == 120);
    CHECK(c.arg[3].buf.pv == (void *)out && c.arg[3].buf.nLen == 32);
    CHECK(c.arg[4].buf.pv == (void *)st && c.arg[4].buf.nLen == 256);
    CHECK(lsfg_npu_rpc_pack_frun(&c, NULL, 0, NULL, 0, offs, 30, 1, st, 32) == 0 && c.arg[3].buf.pv == NULL && c.arg[3].buf.nLen == 0);
    // refused: a negative length, a missing buffer with a length
    CHECK(lsfg_npu_rpc_pack_frun(&c, in, -1, out, 32, offs, 30, 0, st, 32) == LSFG_NPU_AEE_EBADPARM);
    CHECK(lsfg_npu_rpc_pack_bench(&c, 0, NULL, 2, res, 16) == LSFG_NPU_AEE_EBADPARM);
    CHECK(lsfg_npu_rpc_pack_eopen(&c, cfg, 12, blob, 100, NULL, 12) == LSFG_NPU_AEE_EBADPARM);
    // the calls go through the provider with the packed word; eclose with no argument array
    lsfg_npu_rpc p; memset(&p, 0, sizeof p); p.handle_invoke = fake_invoke; p.handle_open = fake_open;
    uint64_t h = 0;
    CHECK(lsfg_npu_thorflow_open(&p, LSFG_NPU_THORFLOW_URI_CDSP, &h) == 0 && h == 77);
    CHECK(lsfg_npu_thorflow_eclose(&p, 5) == 0 && got_scalars == 0x09000000u && got_args == NULL && got_h == 5);
    CHECK(lsfg_npu_thorflow_bench(&p, 6, 12, args, 1, res, 16) == 0 && got_scalars == 0x05020100u && got_args != NULL);
    CHECK(!strcmp(LSFG_NPU_THORFLOW_URI_CDSP, "file:///libthorflow_skel.so?thorflow_skel_handle_invoke&_modver=1.0&_dom=cdsp"));
    // the vendor's library is not on this machine: no provider, a reason, and no crash
    char why[256] = "";
    CHECK(lsfg_npu_rpc_get(why, sizeof why) == NULL && why[0]);
    CHECK(lsfg_npu_rpc_get(NULL, 0) == NULL);
    printf("%d\n", bad);
    return bad != 0;
}
