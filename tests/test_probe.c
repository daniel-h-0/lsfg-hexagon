/* SPDX-License-Identifier: GPL-3.0-or-later */

/* The availability answer against a stand-in for the DSP transport: no engine library, no session for apps, an unsuitable DSP, and DSPs that
 * qualify. Nothing here reaches a DSP. Arguments: an empty folder, and a folder with a file named libthorflow_skel.so. */
#define _GNU_SOURCE
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "lsfg_npu_local.h"
#include "lsfg_npu_vtcm.h"
#include "lsfg_npu_pipe.h"

static int session_rc, open_rc, invoke_rc, sessions, opens, closes, invokes;
static int64_t hvx_units, vtcm_bytes;

static int session_control(uint32_t req, void *data, uint32_t len) {
    const lsfg_npu_rpc_unsigned *u = data;
    assert(req == LSFG_NPU_RPC_SESSION_UNSIGNED_MODULE && len == sizeof *u && u->domain == LSFG_NPU_RPC_CDSP && u->enable == 1);
    sessions++;
    return session_rc;
}
static int handle_open(const char *uri, uint64_t *h) {
    assert(strstr(uri, "_dom=cdsp"));
    opens++;
    if (open_rc) return open_rc;
    *h = 7;
    return 0;
}
static int handle_invoke(uint64_t h, uint32_t scalars, lsfg_npu_rpc_arg *args) {
    assert(h == 7);
    invokes++;
    if (invoke_rc) return invoke_rc;
    const uint32_t *prim = args[0].buf.pv;
    int64_t *res = args[2].buf.pv;
    assert(scalars == LSFG_NPU_RPC_SCALARS(0, LSFG_NPU_MID_BENCH, 2, 1, 0, 0));
    assert(args[0].buf.nLen == 3 * sizeof(uint32_t) && prim[0] == TFB_INFO && prim[2] >= 4);
    assert(args[2].buf.nLen == 8 * (size_t)prim[2]);
    res[0] = hvx_units; res[1] = 0; res[2] = vtcm_bytes; res[3] = vtcm_bytes;
    return 0;
}
static int handle_close(uint64_t h) { assert(h == 7); closes++; return 0; }
static int handle_control(uint64_t h, uint32_t req, void *data, uint32_t len) { (void)h; (void)req; (void)data; (void)len; return 0; }
static void *mem_alloc(int heap, uint32_t flags, int size) { (void)heap; (void)flags; (void)size; return NULL; }
static void mem_free(void *p) { (void)p; }
static int mem_to_fd(void *p) { (void)p; return -1; }
static const lsfg_npu_rpc transport = {"stand-in", session_control, handle_open, handle_invoke, handle_close, handle_control,
                                       mem_alloc, mem_free, mem_to_fd, NULL, NULL};

/* ---- End-to-end mock for Tier 1 (FD slot 0, FP16, 6-HVX auto-scale, dynamic corner) & Tier 2 ---- */
static struct {
    int last_threads, last_out_f16, last_corner, last_vtcm_cap, power_calls;
    int fd_maps, fd_unmaps, fdop_maps, fdop_unmaps, fdop_unmap_all;
    int frun_calls, frun_fd_calls, frame_gen_fd_calls;
    int eopen_rc, frun_fd_rc, mmap_fail_next, mmap_require_nomap, fdop_map_rc, fdop_unmap_rc;
    int no_motion, frun_fd_delay_us, last_t2_flags;
    void (*on_map)(void);
    int64_t hvx, vtcm_bytes, power_rc;
    void *blocks[16]; int fds[16];
} t2m;

static int t2m_session(uint32_t req, void *data, uint32_t len) { (void)req; (void)data; (void)len; return 0; }
static int t2m_open(const char *uri, uint64_t *h) { (void)uri; *h = 99; return 0; }
static int t2m_close(uint64_t h) { assert(h == 99); return 0; }
static int t2m_ctrl(uint64_t h, uint32_t req, void *data, uint32_t len) { (void)h; (void)req; (void)data; (void)len; return 0; }
static void *t2m_alloc(int heap, uint32_t flags, int size) {
    (void)heap; (void)flags;
    char tmpl[] = "/tmp/lsfg-t2m-XXXXXX";
    const int fd = mkstemp(tmpl);
    assert(fd >= 0);
    unlink(tmpl);
    assert(ftruncate(fd, size) == 0);
    void *p = calloc(1, (size_t)size);
    assert(p);
    for (int i = 0; i < 16; i++) if (!t2m.blocks[i]) { t2m.blocks[i] = p; t2m.fds[i] = fd; break; }
    return p;
}
static void t2m_free(void *p) {
    for (int i = 0; i < 16; i++) if (t2m.blocks[i] == p) { close(t2m.fds[i]); t2m.blocks[i] = NULL; t2m.fds[i] = -1; }
    free(p);
}
static int t2m_to_fd(void *p) {
    for (int i = 0; i < 16; i++) if (t2m.blocks[i] == p) return t2m.fds[i];
    return -1;
}
static int t2m_mmap(int domain, int fd, void *addr, int offset, size_t length, int flags) {
    (void)domain; (void)fd; (void)offset; (void)length;
    if (t2m.mmap_fail_next) { t2m.mmap_fail_next--; return LSFG_NPU_AEE_EFAILED; }
    if (t2m.mmap_require_nomap && flags == LSFG_NPU_FASTRPC_MAP_FD) return LSFG_NPU_AEE_EFAILED;
    (void)addr;
    t2m.fd_maps++;
    return 0;
}
static int t2m_munmap(int domain, int fd, void *addr, size_t length) {
    (void)domain; (void)fd; (void)addr; (void)length;
    __atomic_add_fetch(&t2m.fd_unmaps, 1, __ATOMIC_SEQ_CST);   // the service's thread, after the client closed: tests wait on it with an atomic load
    return 0;
}
static int t2m_invoke(uint64_t h, uint32_t scalars, lsfg_npu_rpc_arg *args) {
    assert(h == 99);
    const int method = (int)((scalars >> 24) & 0x1f);
    if (method == LSFG_NPU_MID_BENCH) {
        const uint32_t *p = args[0].buf.pv;
        int64_t *res = args[2].buf.pv;
        if (p[0] == TFB_INFO) {
            const int64_t vb = t2m.vtcm_bytes ? t2m.vtcm_bytes : (8 << 20);
            res[0] = t2m.hvx; res[1] = 0; res[2] = vb; res[3] = vb;
            return 0;
        }
        if (p[0] == TFB_ENGINE_POWER) {
            const int *a = args[1].buf.pv;
            t2m.last_corner = (a[0] >> 4) & 0xf;
            t2m.power_calls++;
            res[0] = 0; res[1] = 0;
            return 0;
        }
        return 0;
    }
    if (method == LSFG_NPU_MID_EOPEN) {
        const int *cfg = args[1].buf.pv;
        int64_t *info = args[3].buf.pv;
        t2m.last_threads = cfg[5];
        t2m.last_vtcm_cap = cfg[7];
        t2m.last_corner = (cfg[9] >> 4) & 0xf;
        t2m.last_out_f16 = cfg[11];
        if (t2m.eopen_rc) return t2m.eopen_rc;
        const int64_t vb = t2m.vtcm_bytes ? t2m.vtcm_bytes : (8 << 20);
        const int64_t acq = (cfg[7] > 0 && cfg[7] < vb) ? cfg[7] : vb;
        if (info && args[3].buf.nLen >= 12 * sizeof(int64_t)) { info[6] = t2m.power_rc; info[8] = acq; }
        return 0;
    }
    if (method == LSFG_NPU_MID_ECLOSE) return 0;
    if (method == LSFG_NPU_MID_FDOP) {
        const uint32_t *p = args[0].buf.pv;
        if (p[0] == TF_FDOP_MAP) { if (t2m.fdop_map_rc) return t2m.fdop_map_rc; if (t2m.on_map) t2m.on_map(); t2m.fdop_maps++; return 0; }
        if (p[0] == TF_FDOP_UNMAP) { if (t2m.fdop_unmap_rc) return t2m.fdop_unmap_rc; t2m.fdop_unmaps++; return 0; }
        if (p[0] == TF_FDOP_UNMAP_ALL) { t2m.fdop_unmap_all++; return 0; }
        return 0;
    }
    if (method == LSFG_NPU_MID_FRUN) {
        t2m.frun_calls++;
        int64_t *st = args[4].buf.pv;
        st[TFF_ST_TOTAL] = 19200; st[TFR_ST_RAN] = 1;
        return 0;
    }
    if (method == LSFG_NPU_MID_FRUN_FD) {
        t2m.frun_fd_calls++;
        if (t2m.frun_fd_rc) return t2m.frun_fd_rc;
        if (t2m.frun_fd_delay_us) usleep((useconds_t)t2m.frun_fd_delay_us);
        int64_t *st = args[2].buf.pv;
        st[TFF_ST_TOTAL] = 19200; st[TFR_ST_RAN] = !t2m.no_motion;
        return 0;
    }
    if (method == LSFG_NPU_MID_FRAME_GEN_FD) {
        const uint32_t *p = args[0].buf.pv;
        if (p[0] < TFG_ARGS_N) return LSFG_NPU_AEE_EBADPARM;
        t2m.frame_gen_fd_calls++;
        t2m.last_t2_flags = ((const int *)args[1].buf.pv)[TFG_ARG_FLAGS];
        int64_t *st = args[2].buf.pv;
        st[TFF_ST_TOTAL] = 38400; st[TFG_ST_MIP_TICKS] = 4000; st[TFG_ST_GEN_TICKS] = 8000; st[TFR_ST_RAN] = 1;
        return 0;
    }
    return LSFG_NPU_AEE_EUNSUPPORTED;
}
static const lsfg_npu_rpc t2m_rpc = {
    "t2m", t2m_session, t2m_open, t2m_invoke, t2m_close, t2m_ctrl,
    t2m_alloc, t2m_free, t2m_to_fd, t2m_mmap, t2m_munmap
};

static void write_tfp2(const char *path, uint32_t w, uint32_t h) {
    unsigned char buf[128];
    memset(buf, 0, sizeof buf);
    memcpy(buf, "TFP2", 4);
    uint32_t hdr[5] = {2, w, h, 7, 0};
    memcpy(buf + 4, hdr, sizeof hdr);
    int32_t sizes[26];
    uint32_t ow0 = 0, oh0 = 0;
    for (int l = 0; l < 7; l++) {
        uint32_t mw = w >> l ? w >> l : 1, mh = h >> l ? h >> l : 1;
        uint32_t ow = ((mw + 1) / 2 + 1) / 2, oh = ((mh + 1) / 2 + 1) / 2;
        if (!l) { ow0 = ow; oh0 = oh; }
        sizes[2 * l] = (int32_t)ow; sizes[2 * l + 1] = (int32_t)oh;
    }
    for (int k = 0; k < 6; k++) {
        sizes[14 + 2 * k] = (int32_t)(ow0 >> k ? ow0 >> k : 1);
        sizes[14 + 2 * k + 1] = (int32_t)(oh0 >> k ? oh0 >> k : 1);
    }
    memcpy(buf + 24, sizes, sizeof sizes);
    FILE *f = fopen(path, "wb");
    assert(f && fwrite(buf, 1, sizeof buf, f) == sizeof buf && fclose(f) == 0);
}

/* What the log says about the clocks: the step, and whether the DSP took it */
static void prepared_line(void *ctx, const char *line) { if (strstr(line, "prepared ")) snprintf(ctx, 1024, "%s", line); }
static void check_clocks_line(const char *dir, int64_t rc, const char *want) {
    char line[1024] = "";
    lsfg_npu_local_config cfg;
    lsfg_npu_local_config_init(&cfg);
    cfg.params_dir = dir; cfg.rpc = &t2m_rpc; cfg.log = prepared_line; cfg.log_ctx = line;
    t2m.power_rc = rc;
    lsfg_npu *n = lsfg_npu_open_fd(lsfg_npu_local_connect(&cfg), 256, 256, LSFG_NPU_MODEL_3);
    assert(n);
    int r = 0;
    for (int i = 0; i < 200 && !(r = lsfg_npu_ready(n)); i++) usleep(5000);
    assert(r == 1 && strstr(line, want));   /* (READY is sent after the line) */
    const int unmaps = __atomic_load_n(&t2m.fd_unmaps, __ATOMIC_SEQ_CST);
    lsfg_npu_close(n);
    for (int i = 0; i < 200 && __atomic_load_n(&t2m.fd_unmaps, __ATOMIC_SEQ_CST) == unmaps; i++) usleep(5000);
    t2m.power_rc = 0;
}
static void on_signal(int sig) { (void)sig; }
static void *interrupt_soon(void *thread) { usleep(20000); pthread_kill(*(pthread_t *)thread, SIGUSR1); return NULL; }

static void test_tier1_tier2_local(void) {
    char dir[] = "/tmp/lsfg-probe-t2-XXXXXX";
    assert(mkdtemp(dir));
    char ppath[256];
    snprintf(ppath, sizeof ppath, "%s/frame_params_256x256.bin", dir);
    write_tfp2(ppath, 256, 256);

    memset(&t2m, 0, sizeof t2m);
    t2m.hvx = 6 << 8;

    lsfg_npu_local_config cfg;
    lsfg_npu_local_config_init(&cfg);
    cfg.params_dir = dir;
    cfg.rpc = &t2m_rpc;

    int sock = lsfg_npu_local_connect(&cfg);
    assert(sock >= 0);
    lsfg_npu *n = lsfg_npu_open_fd(sock, 256, 256, LSFG_NPU_MODEL_3);
    assert(n);
    int r = 0;
    for (int i = 0; i < 200 && !(r = lsfg_npu_ready(n)); i++) usleep(5000);
    assert(r == 1);
    const lsfg_npu_msg *L = lsfg_npu_layout(n);
    assert(((L->plan >> LSFG_NPU_PLAN_F16) & 1u) == 1u);
    assert(((L->plan >> LSFG_NPU_PLAN_TIER2) & 1u) == 1u);
    assert(lsfg_npu_mem_fd(n) >= 0);
    assert(t2m.last_threads == 6 && t2m.last_out_f16 == 1 && t2m.last_corner == 2);
    assert(t2m.fd_maps == 1 && t2m.fdop_maps == 1);

    /* Tier 1 run uses CALL(11) frun_fd, and tight headroom bumps corner 2 -> 1 -> 0 */
    lsfg_npu_msg done;
    assert(lsfg_npu_send_word(n, LSFG_NPU_PLAN_MOTION, 1, 500, 500) && lsfg_npu_recv(n, 2000, &done));
    assert(t2m.frun_fd_calls == 1 && t2m.frun_calls == 0 && t2m.last_corner == 1);
    assert(lsfg_npu_send_word(n, LSFG_NPU_PLAN_MOTION, 2, 500, 500) && lsfg_npu_recv(n, 2000, &done));
    assert(t2m.frun_fd_calls == 2 && t2m.last_corner == 0);

    /* a signal on the waiting thread does not end the wait */
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal;
    assert(sigaction(SIGUSR1, &sa, NULL) == 0);
    pthread_t self = pthread_self(), other;
    t2m.frun_fd_delay_us = 100000;
    assert(pthread_create(&other, NULL, interrupt_soon, &self) == 0);
    assert(lsfg_npu_send_word(n, LSFG_NPU_PLAN_MOTION, 3, 5000, 5000) && lsfg_npu_recv(n, 5000, &done));
    assert(pthread_join(other, NULL) == 0);
    t2m.frun_fd_delay_us = 0;

    /* AEE_EUNSUPPORTED on CALL(11) transparently falls back to CALL(10) frun */
    t2m.frun_fd_rc = (int)(LSFG_NPU_AEE_DSP_OFFSET + LSFG_NPU_AEE_EUNSUPPORTED);
    assert(lsfg_npu_send_word(n, LSFG_NPU_PLAN_MOTION, 4, 5000, 5000) && lsfg_npu_recv(n, 2000, &done));
    assert(t2m.frun_calls == 1);
    t2m.frun_fd_rc = 0;

    /* Tier 2 map / run / unmap + map refusal leaves connection alive */
    int ahb_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
    assert(ahb_fd >= 0);
    int slot1 = lsfg_npu_t2_map(n, ahb_fd, 4096, 2000);
    int slot2 = lsfg_npu_t2_map(n, ahb_fd, 4096, 2000);
    int slot3 = lsfg_npu_t2_map(n, ahb_fd, 4096, 2000);
    assert(slot1 >= 1 && slot2 >= 1 && slot3 >= 1 && slot1 != slot2 && slot2 != slot3);

    int32_t t2[16] = {0};
    t2[TFG_ARG_FLAGS] = TFG_DO_MIPMAPS | TFG_DO_GENERATE | TFG_CACHE_INV_CUR | TFG_CACHE_FLUSH_OUT;
    t2[TFG_ARG_PREV_SLOT] = slot1; t2[TFG_ARG_PREV_STRIDE] = 1024;
    t2[TFG_ARG_CUR_SLOT] = slot2;  t2[TFG_ARG_CUR_STRIDE] = 1024;
    t2[TFG_ARG_OUT_SLOT] = slot3;  t2[TFG_ARG_OUT_STRIDE] = 1024;
    t2[TFG_ARG_IMG_W] = 256;       t2[TFG_ARG_IMG_H] = 256;
    assert(lsfg_npu_t2_send(n, LSFG_NPU_PLAN_MOTION, 5, 0, t2, 1000, 1000) && lsfg_npu_recv(n, 2000, &done));
    assert(done.has_motion == 1 && t2m.frame_gen_fd_calls == 1);

    /* a frame refused before the engine saw it is no neighbour of the next one: that starts the history again */
    t2[TFG_ARG_CUR_SLOT] = -1;
    assert(lsfg_npu_t2_send(n, LSFG_NPU_PLAN_MOTION, 6, 0, t2, 1000, 1000) && !lsfg_npu_recv(n, 2000, &done));
    assert(t2m.frame_gen_fd_calls == 1);
    t2[TFG_ARG_CUR_SLOT] = slot2;
    assert(lsfg_npu_t2_send(n, LSFG_NPU_PLAN_MOTION, 7, 0, t2, 1000, 1000) && lsfg_npu_recv(n, 2000, &done));
    assert(t2m.frame_gen_fd_calls == 2 && done.history == 1 && (t2m.last_t2_flags & TFR_RESET));

    /* Refused T2_MAP returns 0 (matching FAIL) without killing the session, even if raw FastRPC rc == SESSION_GONE (5) */
    t2m.mmap_fail_next = 3;
    assert(lsfg_npu_t2_map(n, ahb_fd, 4096, 2000) == 0);
    t2m.fdop_map_rc = LSFG_NPU_FAIL_SESSION_GONE;
    assert(lsfg_npu_t2_map(n, ahb_fd, 4096, 2000) == 0);
    t2m.fdop_map_rc = 0;
    assert(lsfg_npu_t2_unmap(n, slot3, 2000) == 1);
    assert(lsfg_npu_t2_unmap(n, slot2, 2000) == 1);

    /* Unmap error returns 0 and retires the server session cleanly; subsequent T2_MAP returns -2 (session gone) */
    t2m.fdop_unmap_rc = LSFG_NPU_AEE_EFAILED;
    assert(lsfg_npu_t2_unmap(n, slot1, 2000) == 0);
    t2m.fdop_unmap_rc = 0;
    assert(lsfg_npu_t2_map(n, ahb_fd, 4096, 2000) == -2);
    close(ahb_fd);

    lsfg_npu_close(n);
    usleep(50000);
    assert(t2m.fd_maps == t2m.fd_unmaps);

    /* map_static=0 skips persistent slot-0 mapping while still probing Tier 2 */
    memset(&t2m, 0, sizeof t2m);
    t2m.hvx = 6 << 8;
    cfg.map_static = 0;
    sock = lsfg_npu_local_connect(&cfg);
    assert(sock >= 0);
    n = lsfg_npu_open_fd(sock, 256, 256, LSFG_NPU_MODEL_3);
    assert(n);
    r = 0;
    for (int i = 0; i < 200 && !(r = lsfg_npu_ready(n)); i++) usleep(5000);
    assert(r == 1);
    L = lsfg_npu_layout(n);
    assert(((L->plan >> LSFG_NPU_PLAN_TIER2) & 1u) == 1u);
    assert(t2m.fd_maps == 0 && t2m.fdop_maps == 0);
    lsfg_npu_close(n);
    usleep(50000);

    /* the self-test: a run too short to time says 0, and an engine that generates no motion does not pass */
    {
        char report[2048];
        cfg.map_static = 1;
        assert(lsfg_npu_local_selftest(&cfg, 256, 256, 5, LSFG_NPU_PLAN_MOTION, 2, report, sizeof report) == 0);
        assert(strstr(report, "best 0.00, worst") && !strstr(report, "1000000"));
        t2m.no_motion = 1;
        assert(lsfg_npu_local_selftest(&cfg, 256, 256, 5, LSFG_NPU_PLAN_MOTION, 2, report, sizeof report) == 1);
        assert(strstr(report, "no motion"));
        t2m.no_motion = 0;
    }

    /* Engine frame_fd / frame_gen_fd validate stats/nst and never write past nst */
    {
        lsfg_npu_engine *eng = NULL;
        lsfg_npu_engine_options fo;
        lsfg_npu_engine_default_options(&fo);
        char err[128] = {0};
        assert(lsfg_npu_engine_open_frame(&t2m_rpc, &eng, 256, 256, ppath, &fo, err, sizeof err) == 0);
        assert(lsfg_npu_engine_vtcm_bytes(eng) == (8u << 20));
        int offs[8] = {0};
        int gargs[TFG_ARGS_N] = {0};
        assert(lsfg_npu_engine_frame_fd(eng, -1, 0, 0, -1, 0, 0, offs, TFR_GEN_ONLY, NULL, -1) == LSFG_NPU_AEE_EBADPARM);
        assert(lsfg_npu_engine_frame_fd(eng, -1, 0, 0, -1, 0, 0, offs, TFR_GEN_ONLY, NULL, 1) == LSFG_NPU_AEE_EBADPARM);
        assert(lsfg_npu_engine_frame_gen_fd(eng, gargs, NULL, -1) == LSFG_NPU_AEE_EBADPARM);
        assert(lsfg_npu_engine_frame_gen_fd(eng, gargs, NULL, 1) == LSFG_NPU_AEE_EBADPARM);
        int64_t st[2] = {0, 0x55AA1234LL};
        assert(lsfg_npu_engine_frame_fd(eng, -1, 0, 0, -1, 0, 0, offs, TFR_GEN_ONLY, st, 1) == 0);
        assert(st[0] == 19200 && st[1] == 0x55AA1234LL);
        st[0] = 0;
        assert(lsfg_npu_engine_frame_gen_fd(eng, gargs, st, 1) == 0);
        assert(st[0] == 38400 && st[1] == 0x55AA1234LL);
        lsfg_npu_engine_close(eng);

        /* 4 MB VTCM device + vtcm_bytes option forwarding + distinct 0x7f04 / 0x7f02 errors */
        t2m.vtcm_bytes = 4 << 20;
        t2m.hvx = 4 << 8;
        fo.threads = 0;
        fo.vtcm_bytes = 4 << 20;
        assert(lsfg_npu_engine_open_frame(&t2m_rpc, &eng, 256, 256, ppath, &fo, err, sizeof err) == 0);
        assert(t2m.last_threads == 4 && t2m.last_vtcm_cap == (4 << 20));
        assert(lsfg_npu_engine_vtcm_bytes(eng) == (4u << 20));
        lsfg_npu_engine_close(eng);

        t2m.eopen_rc = 0x7f04;
        err[0] = 0;
        assert(lsfg_npu_engine_open_frame(&t2m_rpc, &eng, 256, 256, ppath, &fo, err, sizeof err) == 0x7f04);
        assert(strstr(err, "VTCM") != NULL);
        t2m.eopen_rc = 0x7f02;
        err[0] = 0;
        assert(lsfg_npu_engine_open_frame(&t2m_rpc, &eng, 256, 256, ppath, &fo, err, sizeof err) == 0x7f02);
        assert(strstr(err, "does not fit") != NULL);
        t2m.eopen_rc = 0;

        /* six workers have no room at 2048x1280 in 8 MB, five do; a number that was asked for is left alone; a size that fits with none
           is asked for as it is, for the library to refuse; and LSFG 4 is not looked at here (test_l4.c) */
        char wide[256];
        const struct { int w, h, vtcm_mb, cap_mb, hvx, asked, used; } room[] = {
            {2048, 1280, 8, 0, 6, 0, 5}, {2048, 1280, 8, 0, 8, 0, 5}, {2048, 1280, 8, 0, 4, 0, 4}, {2048, 1280, 8, 0, 6, 6, 6}, {1920, 1080, 8, 0, 6, 0, 6},
            {2048, 1280, 4, 0, 6, 0, 6}, {2048, 1280, 8, 4, 6, 0, 6}, {2432, 1523, 8, 0, 6, 0, 6}};
        for (size_t k = 0; k < sizeof room / sizeof *room; k++) {
            snprintf(wide, sizeof wide, "%s/wide.bin", dir);
            write_tfp2(wide, room[k].w, room[k].h);
            t2m.vtcm_bytes = room[k].vtcm_mb << 20; t2m.hvx = room[k].hvx << 8;
            fo.vtcm_bytes = room[k].cap_mb << 20; fo.threads = room[k].asked;
            assert(lsfg_npu_engine_open_frame(&t2m_rpc, &eng, room[k].w, room[k].h, wide, &fo, err, sizeof err) == 0);
            if (t2m.last_threads != room[k].used) { printf("%dx%d (case %zu): %d workers, not %d\n", room[k].w, room[k].h, k, t2m.last_threads, room[k].used); abort(); }
            assert(lsfg_npu_engine_threads(eng) == room[k].used);
            lsfg_npu_engine_close(eng);
            unlink(wide);
        }
        fo.vtcm_bytes = 0; fo.threads = 0;
        t2m.hvx = 4 << 8;
        t2m.vtcm_bytes = 0;
    }
    check_clocks_line(dir, 0, "corner 2 (auto), ");
    check_clocks_line(dir, -1, "corner 2 (auto) refused");

    unlink(ppath);
    rmdir(dir);
}

/* The pipe after a refused Tier 2 map, against the in-process service: the refusal sets the pipe's flag and turns Tier 2 off,
   lsfg_npu_pipe_t2_clear_refused() forgets it and the next job maps its buffer afresh, and a new READY clears it too. */
static int pipe_up(lsfg_npu_pipe *p, const lsfg_npu_xfer *x) {
    uint32_t ow = 0, oh = 0;
    int up = 0;
    for (int i = 0; i < 400 && !(up = lsfg_npu_pipe_service(p, x, 1, &ow, &oh, NULL)); i++) usleep(5000);
    return up;
}

static lsfg_npu_pipe *forget_pipe;
static int forget_fd;
static void forget_while_mapping(void) { t2m.on_map = NULL; lsfg_npu_pipe_t2_forget_fd(forget_pipe, forget_fd); }

static void test_pipe_t2_refused(void) {
    char dir[] = "/tmp/lsfg-probe-pipe-XXXXXX";
    assert(mkdtemp(dir));
    char ppath[256];
    snprintf(ppath, sizeof ppath, "%s/frame_params_256x256.bin", dir);
    write_tfp2(ppath, 256, 256);

    memset(&t2m, 0, sizeof t2m);
    t2m.hvx = 4 << 8;
    lsfg_npu_local_config cfg;
    lsfg_npu_local_config_init(&cfg);
    cfg.params_dir = dir;
    cfg.rpc = &t2m_rpc;

    lsfg_npu_host host;
    memset(&host, 0, sizeof host);
    lsfg_npu_pipe *p = lsfg_npu_pipe_new(&host);
    assert(p);
    lsfg_npu_pipe_set_connect(p, lsfg_npu_local_open, &cfg);
    lsfg_npu_xfer x;
    memset(&x, 0, sizeof x);
    for (int l = 0; l < LSFG_NPU_LEVELS; l++) {
        x.w[l] = (256u >> l) ? (256u >> l) : 1u;
        x.h[l] = (256u >> l) ? (256u >> l) : 1u;
    }
    /* the pipeline does not fit the NPU's memory: the hello says so, and says nothing of the kind for another failure */
    for (int k = 0; k < 2; k++) {
        t2m.eopen_rc = k ? 0x7f01 : LSFG_NPU_FAIL_FLOW_MEMORY;
        uint32_t ow = 0, oh = 0;
        int hello = 0;
        for (int i = 0; i < 800 && !hello; i++) { assert(!lsfg_npu_pipe_service(p, &x, 1, &ow, &oh, &hello)); usleep(5000); }
        assert(k ? hello == -1 : hello == LSFG_NPU_READY_FLOW_MEMORY);
        lsfg_npu_pipe_close(p);
    }
    t2m.eopen_rc = 0;

    assert(pipe_up(p, &x) == 1);
    const uint64_t first = lsfg_npu_pipe_conn_id(p);
    assert(lsfg_npu_pipe_t2_ok(p) && !lsfg_npu_pipe_t2_refused(p));
    assert(lsfg_npu_pipe_start(p));

    const int fa = open("/dev/null", O_RDONLY | O_CLOEXEC), fb = open("/dev/null", O_RDONLY | O_CLOEXEC);
    assert(fa >= 0 && fb >= 0);
    const lsfg_npu_t2_buf a_buf = {.fd = fa, .stride = 1024, .size = 4096, .slot_id = 0, .handle = NULL};
    const lsfg_npu_t2_buf b_buf = {.fd = fb, .stride = 1024, .size = 4096, .slot_id = 0, .handle = NULL};
    lsfg_npu_t2_answer ans;

    /* refused: the job answers map_failed, the flag is set, Tier 2 is off, and the connection stays */
    t2m.fdop_map_rc = (int)LSFG_NPU_AEE_EFAILED;
    assert(lsfg_npu_pipe_t2_post(p, 1, 1, NULL, &a_buf, 256, 256, 100, 2000, 0));
    memset(&ans, 0, sizeof ans);
    lsfg_npu_pipe_t2_join(p, &ans);
    assert(!ans.ok && ans.map_failed);
    assert(lsfg_npu_pipe_t2_refused(p) && !lsfg_npu_pipe_t2_ok(p) && lsfg_npu_pipe_connected(p));

    /* cleared: Tier 2 is on again, and the same buffer is asked for again (a refused entry keeps no slot) */
    t2m.fdop_map_rc = 0;
    lsfg_npu_pipe_t2_clear_refused(p);
    assert(!lsfg_npu_pipe_t2_refused(p) && lsfg_npu_pipe_t2_ok(p));
    const int maps = t2m.fdop_maps;
    assert(lsfg_npu_pipe_t2_post(p, 2, 2, NULL, &a_buf, 256, 256, 100, 2000, 0));
    memset(&ans, 0, sizeof ans);
    lsfg_npu_pipe_t2_join(p, &ans);
    assert(ans.ok && ans.input_ok && !ans.map_failed && t2m.fdop_maps == maps + 1 && !lsfg_npu_pipe_t2_refused(p));

    /* refused again, then a new connection: the flag outlasts the old one and the new READY clears it */
    t2m.fdop_map_rc = (int)LSFG_NPU_AEE_EFAILED;
    assert(lsfg_npu_pipe_t2_post(p, 3, 3, NULL, &b_buf, 256, 256, 100, 2000, 0));
    memset(&ans, 0, sizeof ans);
    lsfg_npu_pipe_t2_join(p, &ans);
    assert(ans.map_failed && lsfg_npu_pipe_t2_refused(p));
    t2m.fdop_map_rc = 0;
    lsfg_npu_pipe_close(p);
    assert(!lsfg_npu_pipe_connected(p) && lsfg_npu_pipe_t2_refused(p));
    assert(pipe_up(p, &x) == 1);
    assert(lsfg_npu_pipe_conn_id(p) > first);
    assert(!lsfg_npu_pipe_t2_refused(p) && lsfg_npu_pipe_t2_ok(p));

    /* forgotten while its map call is under way: the job fails, but nothing timed out */
    forget_pipe = p; forget_fd = fa;
    t2m.on_map = forget_while_mapping;
    assert(lsfg_npu_pipe_t2_post(p, 4, 4, NULL, &a_buf, 256, 256, 100, 2000, 0));
    memset(&ans, 0, sizeof ans);
    lsfg_npu_pipe_t2_join(p, &ans);
    assert(!t2m.on_map && !ans.ok && !ans.map_failed && !ans.map_timed_out);

    /* both connections' static maps are unmapped: the service does it on its own thread once the client has closed */
    lsfg_npu_pipe_close(p);
    for (int i = 0; i < 400 && __atomic_load_n(&t2m.fd_unmaps, __ATOMIC_SEQ_CST) != t2m.fd_maps; i++) usleep(5000);
    assert(t2m.fd_maps >= 2 && __atomic_load_n(&t2m.fd_unmaps, __ATOMIC_SEQ_CST) == t2m.fd_maps);
    close(fa);
    close(fb);
    unlink(ppath);
    rmdir(dir);
}

static lsfg_npu_local_state probe(const char *dsp_dir) {
    lsfg_npu_local_config config;
    lsfg_npu_local_status status;
    lsfg_npu_local_config_init(&config);
    config.dsp_dir = dsp_dir;
    config.rpc = &transport;
    sessions = opens = closes = invokes = 0;
    const lsfg_npu_local_state state = (lsfg_npu_local_state)lsfg_npu_local_probe(&config, &status);
    assert(state == status.state && status.reason[0] && strlen(status.reason) < sizeof status.reason);
    assert(opens == closes + (open_rc != 0));
    return state;
}

int main(int argc, char **argv) {
    assert(argc == 3);
    const char *empty = argv[1], *installed = argv[2];

    /* without the engine's library in the app's folder the DSP is not asked at all */
    assert(probe(empty) == LSFG_NPU_LOCAL_NO_DSP_LIBRARY && sessions == 0 && opens == 0);

    /* a DSP that takes no session from an app */
    session_rc = LSFG_NPU_AEE_EUNSUPPORTED;
    assert(probe(installed) == LSFG_NPU_LOCAL_NO_DSP && sessions == 1 && opens == 0);
    session_rc = 0;
    open_rc = (int)(LSFG_NPU_AEE_DSP_OFFSET + LSFG_NPU_AEE_DEFAULT_PROCESS);
    assert(probe(installed) == LSFG_NPU_LOCAL_NO_DSP && opens == 1 && invokes == 0);
    open_rc = LSFG_NPU_AEE_ENOSUCHDEVICE;
    assert(probe(installed) == LSFG_NPU_LOCAL_NO_DSP);
    open_rc = 0;
    hvx_units = 4 << 8; vtcm_bytes = 8 << 20;
    assert(probe(installed) == LSFG_NPU_LOCAL_OK);

    /* a library the DSP cannot load */
    open_rc = LSFG_NPU_AEE_ENOSUCHMOD;
    assert(probe(installed) == LSFG_NPU_LOCAL_NO_DSP_LIBRARY && opens == 1);
    open_rc = 0;

    /* the answer comes from what the DSP reports, not from its model: too little, enough, and more than today's */
    hvx_units = 0; vtcm_bytes = 8 << 20;
    assert(probe(installed) == LSFG_NPU_LOCAL_DSP_UNSUITABLE);
    hvx_units = 4 << 8; vtcm_bytes = 0;
    assert(probe(installed) == LSFG_NPU_LOCAL_DSP_UNSUITABLE);
    hvx_units = 4 << 8; vtcm_bytes = 2 << 20;
    assert(probe(installed) == LSFG_NPU_LOCAL_DSP_UNSUITABLE);
    hvx_units = 4 << 8; vtcm_bytes = 4 << 20;
    assert(probe(installed) == LSFG_NPU_LOCAL_OK && sessions == 1 && opens == 1 && invokes == 1);
    hvx_units = 4 << 8; vtcm_bytes = 8 << 20;
    assert(probe(installed) == LSFG_NPU_LOCAL_OK && sessions == 1 && opens == 1 && invokes == 1);
    hvx_units = 8 << 8 | 8; vtcm_bytes = 64 << 20;
    assert(probe(installed) == LSFG_NPU_LOCAL_OK);
    /* what fits there: the status is enough, no DSP is asked again */
    {
        lsfg_npu_local_status st;
        uint32_t ow = 1, oh = 1;
        memset(&st, 0, sizeof st);
        assert(lsfg_npu_local_flow_fits(&st, LSFG_NPU_MODEL_3, 1280, 720, &ow, &oh) == -1 && !ow && !oh);
        assert(lsfg_npu_local_flow_fits(NULL, LSFG_NPU_MODEL_3, 1280, 720, NULL, NULL) == -1);
        st.have_dsp = 1; st.dsp.hvx128 = 6; st.dsp.vtcm_bytes = 8 << 20;
        assert(lsfg_npu_local_flow_fits(&st, LSFG_NPU_MODEL_3, 1920, 1080, &ow, &oh) == 1 && ow == 1920 && oh == 1080);
        /* it fits with five workers: a little smaller, all six have room */
        assert(lsfg_npu_local_flow_fits(&st, LSFG_NPU_MODEL_3, 2048, 1280, &ow, &oh) == 1 && ow > 1920 && ow < 2048 && oh == 1280 * ow / 2048);
        assert(lsfg_npu_local_flow_fits(&st, LSFG_NPU_MODEL_4, 1280, 720, NULL, NULL) == 1);
        /* the size of the report (80 % of a 3040x1904 screen): a smaller one of its shape */
        assert(lsfg_npu_local_flow_fits(&st, LSFG_NPU_MODEL_3, 2432, 1523, &ow, &oh) == 0 && ow > 1824 && ow < 2432 && oh == 1523 * ow / 2432);
        assert(lsfg_npu_local_flow_fits(&st, LSFG_NPU_MODEL_3, ow, oh, NULL, NULL) == 1 && lsfg_npu_vtcm_workers(LSFG_NPU_MODEL_3, ow + 1, 1523 * (ow + 1) / 2432, 6, 8 << 20) == 5);
        printf("the largest flow like 2432x1523 in 8 MB: %ux%u\n", ow, oh);
        st.dsp.vtcm_bytes = 4 << 20;
        assert(lsfg_npu_local_flow_fits(&st, LSFG_NPU_MODEL_4, 768, 432, NULL, NULL) == 1);
        assert(lsfg_npu_local_flow_fits(&st, LSFG_NPU_MODEL_4, 1280, 720, &ow, &oh) == 0 && ow >= 768 && ow < 1280);
        printf("the largest LSFG 4 flow like 1280x720 in 4 MB: %ux%u\n", ow, oh);
        assert(lsfg_npu_local_flow_fits(&st, LSFG_NPU_MODEL_4, 40, 40, &ow, &oh) == 0 && !ow && !oh);
    }

    /* a library that does not answer */
    invoke_rc = LSFG_NPU_AEE_EFAILED;
    assert(probe(installed) == LSFG_NPU_LOCAL_FAILED && closes == 1);
    invoke_rc = 0;

    /* the three images the generate pass reads, by the names the engine gives its outputs */
    int image = -1, channel = -1;
    assert(lsfg_npu_motion_place("g0m", 4, &image, &channel) && image == 0 && channel == 0);
    assert(lsfg_npu_motion_place("d0o1", 4, &image, &channel) && image == 1 && channel == 0);
    assert(lsfg_npu_motion_place("d0_o2", 4, &image, &channel) && image == 2 && channel == 0);
    assert(!lsfg_npu_motion_place("d0_o2", 2, &image, &channel) && !lsfg_npu_motion_place("other", 4, &image, &channel));

    /* 16-bit codes to half floats: value = (code + zero) * scale */
    const uint16_t codes[8] = {32768, 33024, 32512, 0, 65535, 32769, 40000, 20000};
    uint16_t halves[8];
    lsfg_npu_codes_to_half(codes, halves, 2, 4, 0, -32768, 1.0f / 256.0f);
    for (int i = 0; i < 8; i++) {
        const float want = (float)((int)codes[i] - 32768) / 256.0f;
        assert(fabsf(lsfg_npu_half_to(halves[i]) - want) <= fabsf(want) / 1024.0f);
    }

    /* default config uses dynamic corner (-1) */
    {
        lsfg_npu_local_config c;
        lsfg_npu_local_config_init(&c);
        assert(c.corner == -1 && c.map_static == 1 && c.allow_sleep == 0);
    }

    /* End-to-end Tier 1 FD + FP16 + 6-HVX auto-scale + dynamic corner + Tier 2 map/run/unmap/fallback */
    test_tier1_tier2_local();
    /* The pipe's refused Tier 2 map: set, cleared by the client, cleared by a new READY */
    test_pipe_t2_refused();
    puts("PASS");
    return 0;
}
