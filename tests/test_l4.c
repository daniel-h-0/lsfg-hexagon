/* SPDX-License-Identifier: GPL-3.0-or-later */

/* LSFG 4 from a host's worker (lsfg_npu_pipe) to the DSP's kernels and back, all of it here: the worker, the socket, the serving
 * thread, the remote call's two ends, the engine (tests/l4_dsp.cpp). The results are those of the pipeline called directly.
 *   test_l4 [parameters.bin | Lossless.dll]     (without one: made-up parameters) */
#define _GNU_SOURCE   /* memfd_create */
#include "lsfg_npu_local.h"
#include "lsfg_npu_params.h"
#include "lsfg_npu_pipe.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

extern int dsp_vtcm_mb, dsp_threads_absent, dsp_hvx, dsp_slow_ms, dsp_workers, dsp_live_vtcm, dsp_live_pools, dsp_live_maps, dsp_live_votes;
extern int dsp_arch, dsp_unit_no, dsp_unit_lock_no, dsp_unit_wait_us, dsp_unit_locks, dsp_unit_votes, dsp_unit_asked, dsp_unit_wrong;
enum { UNIT_ATTRIBUTE = 1, UNIT_VOTE, UNIT_ACQUIRE, UNIT_THREAD, UNIT_LOCK, UNIT_SLOW };   /* where the matrix unit is refused, or comes late */
extern struct { uintptr_t p; size_t n; } dsp_read, dsp_wrote;
int thorflow_skel_handle_invoke(uint64_t h, uint32_t sc, lsfg_npu_rpc_arg *a);
int thorflow_open(const char *uri, uint64_t *h);
int thorflow_close(uint64_t h);
void ref_close(void);
int ref_open(const void *blob, int w, int h);
int ref_frame(const uint8_t *const *mip, uint8_t *const *out, int reset);
int made_up_blob(void *to, uint32_t seed);
void spoil_blob(void *blob, int how);

static int bad, compared;
#define CHECK(c, ...) do { if (!(c)) { printf("FAILED line %d: %s: ", __LINE__, #c); printf(__VA_ARGS__); printf("\n"); bad++; } } while (0)

/* ---- the transport: the calls go straight to the DSP's end; shared memory is a file in memory */
static int no_fd_calls, invokes;
static int session_control(uint32_t req, void *d, uint32_t n) { (void)req; (void)d; (void)n; return 0; }
static int handle_open(const char *uri, uint64_t *h) { return thorflow_open(uri, h); }
static int handle_close(uint64_t h) { return thorflow_close(h); }
static int handle_control(uint64_t h, uint32_t req, void *d, uint32_t n) { (void)h; (void)req; (void)d; (void)n; return 0; }
static int handle_invoke(uint64_t h, uint32_t sc, lsfg_npu_rpc_arg *a) {
    invokes++;
    if (no_fd_calls && ((sc >> 24) & 31) == 11) return LSFG_NPU_AEE_EUNSUPPORTED;   /* an older DSP library: no frun_fd */
    return thorflow_skel_handle_invoke(h, sc, a);
}
static struct { void *p; size_t n; int fd; } mem[4];
static void *mem_alloc(int heap, uint32_t flags, int size) {
    (void)heap; (void)flags;
    for (int i = 0; i < 4; i++) if (!mem[i].p) {
        mem[i].fd = memfd_create("shared", MFD_CLOEXEC); mem[i].n = (size_t)size;
        if (mem[i].fd < 0 || ftruncate(mem[i].fd, size)) return NULL;
        mem[i].p = mmap(NULL, (size_t)size, PROT_READ | PROT_WRITE, MAP_SHARED, mem[i].fd, 0);
        return mem[i].p == MAP_FAILED ? (mem[i].p = NULL) : mem[i].p;
    }
    return NULL;
}
static void mem_free(void *p) { for (int i = 0; i < 4; i++) if (p && mem[i].p == p) { munmap(p, mem[i].n); close(mem[i].fd); mem[i].p = NULL; } }
static int mem_to_fd(void *p) { for (int i = 0; i < 4; i++) if (mem[i].p == p) return mem[i].fd; return -1; }
static int rpc_mmap(int d, int fd, void *a, int off, size_t n, int fl) { (void)d; (void)fd; (void)a; (void)off; (void)n; (void)fl; return 0; }
static int rpc_munmap(int d, int fd, void *a, size_t n) { (void)d; (void)fd; (void)a; (void)n; return 0; }
static const lsfg_npu_rpc transport = {.name = "here", .session_control = session_control, .handle_open = handle_open, .handle_invoke = handle_invoke, .handle_close = handle_close,
                                       .handle_control = handle_control, .mem_alloc = mem_alloc, .mem_free = mem_free, .mem_to_fd = mem_to_fd, .fastrpc_mmap = rpc_mmap, .fastrpc_munmap = rpc_munmap};

/* ---- pictures: patches and noise that move, under a menu that does not */
enum { SHOTS = 8 };   /* a session's frames at most: made, and the reference's results for them, before the service gets the first */
static struct shot { uint8_t *mip[LSFG_NPU_L4_LEVELS], *want[LSFG_NPU_L4_OUTS]; int number, history, motion; } shots[SHOTS];
static uint8_t *got[LSFG_NPU_L4_OUTS];
static uint32_t W, H, extra;   /* extra: bytes past the padded row in the host's own images */
static int levels;
static uint32_t mip_stride(int l) { return lsfg_npu_l4_pitch(lsfg_npu_l4_size(W, l), 4); }
static void form(int k, uint32_t *w, uint32_t *h, uint32_t *bytes) { int l; uint32_t ch, b; lsfg_npu_l4_form(k, &l, &ch, &b); *w = lsfg_npu_l4_size(W, l); *h = lsfg_npu_l4_size(H, l); *bytes = ch * b; }
static void images(uint32_t w, uint32_t h) {
    W = w; H = h; levels = lsfg_npu_l4_levels(w, h);
    for (int l = 0; l < LSFG_NPU_L4_LEVELS; l++) for (int i = 0; i < SHOTS; i++) {
        free(shots[i].mip[l]);
        shots[i].mip[l] = l < levels ? aligned_alloc(128, (size_t)mip_stride(l) * lsfg_npu_l4_size(h, l)) : NULL;
    }
    for (int k = 0; k < LSFG_NPU_L4_OUTS; k++) {
        uint32_t ow, oh, b; form(k, &ow, &oh, &b);
        const size_t n = (size_t)lsfg_npu_l4_pitch(ow, b) * oh;
        for (int i = 0; i < SHOTS; i++) { free(shots[i].want[k]); shots[i].want[k] = aligned_alloc(128, n); memset(shots[i].want[k], 0, n); }
        free(got[k]); got[k] = malloc(n + (size_t)extra * oh);
    }
}
static uint32_t hash(uint32_t x, uint32_t y) { uint32_t v = x * 374761393u + y * 668265263u; v = (v ^ v >> 13) * 1274126177u; return v ^ v >> 16; }
static void picture(uint8_t *const *mip, int n) {
    for (int l = 0; l < levels; l++) {
        const uint32_t w = lsfg_npu_l4_size(W, l), h = lsfg_npu_l4_size(H, l);
        memset(mip[l], 0xEE, (size_t)mip_stride(l) * h);
        for (uint32_t y = 0; y < h; y++) for (uint32_t x = 0; x < w; x++) {
            uint8_t *p = mip[l] + (size_t)y * mip_stride(l) + 4 * x;
            const int menu = x < w / 5 && y < h / 4;
            const uint32_t u = ((x << l) + (menu ? 0 : (uint32_t)n * 5)) >> 3, v = ((y << l) + (menu ? 0 : (uint32_t)n * 2)) >> 3, c = hash(u, v);
            p[0] = (uint8_t)c; p[1] = (uint8_t)(c >> 8); p[2] = (uint8_t)(c >> 16); p[3] = 255;
        }
    }
}
static void fill(lsfg_npu_xfer *x, uint8_t *const *mip) {
    memset(x, 0, sizeof *x);
    x->model = LSFG_NPU_MODEL_4; x->w[0] = W; x->h[0] = H;
    for (int l = 0; l < levels; l++) { x->l4_mip[l] = mip[l]; x->l4_mip_stride[l] = l & 1 ? mip_stride(l) : 0; }
    for (int k = 0; k < LSFG_NPU_L4_OUTS; k++) { uint32_t ow, oh, b; form(k, &ow, &oh, &b); x->l4_out[k] = got[k]; x->l4_out_stride[k] = extra ? lsfg_npu_l4_pitch(ow, b) + extra : 0; }
}
static void compare(const char *what, int n) {   /* the images the worker gave against frame n's */
    uint8_t *const *want = shots[n].want;
    for (int k = 0; k < LSFG_NPU_L4_OUTS; k++) {
        uint32_t w, h, b; form(k, &w, &h, &b);
        const size_t pitch = lsfg_npu_l4_pitch(w, b);
        uint32_t y = 0;
        while (y < h && !memcmp(want[k] + y * pitch, got[k] + y * (pitch + extra), (size_t)w * b)) y++;
        CHECK(y == h, "%s: %ux%u frame %d image %d differs in row %u", what, W, H, n, k, y);
        compared++;
    }
}
static int busy(uint8_t *const *want) {   /* the results are worth comparing: more than one value in every image */
    int n = 0;
    for (int k = 0; k < LSFG_NPU_L4_OUTS; k++) {
        uint32_t w, h, b; form(k, &w, &h, &b);
        const uint8_t *p = want[k]; const size_t pitch = lsfg_npu_l4_pitch(w, b);
        int differs = 0;
        for (uint32_t y = 0; y < h && !differs; y++) for (uint32_t x = 0; x < w && !differs; x++) differs = memcmp(p + y * pitch + (size_t)x * b, p, b) != 0;
        n += differs;
    }
    return n;
}

static char last_line[768], unit_line[768];
static void log_line(void *ctx, const char *line) {
    (void)ctx;
    snprintf(last_line, sizeof last_line, "%s", line);
    if (strstr(line, "matrix unit")) snprintf(unit_line, sizeof unit_line, "%s", line);
}
static int up(lsfg_npu_pipe *p, const lsfg_npu_xfer *x) {   /* 1: ready; else lsfg_npu_ready's answer */
    uint32_t ow, oh; int hello = 0;
    for (int i = 0; i < 1000; i++) { if (lsfg_npu_pipe_service(p, x, 1, &ow, &oh, &hello)) return 1; if (hello < 0) return hello; usleep(2000); }
    return 0;
}
static int left(void) { return dsp_live_vtcm + dsp_live_pools + dsp_live_maps + dsp_live_votes; }
static void settle(void) { for (int i = 0; i < 500 && left(); i++) usleep(2000); }

/* n frames in order, then two after a gap in the numbers. overlap: the next frame is posted while the service has the one before */
static int anew = -1;   /* the frame at which the engine starts afresh by itself */
static void session(const void *blob, const lsfg_npu_local_config *cfg, uint32_t w, uint32_t h, int n, int overlap, const char *what) {
    images(w, h);
    CHECK(ref_open(blob, (int)w, (int)h) == levels, "%s: levels of %ux%u", what, w, h);
    int shows = 0;
    n += 2;
    for (int i = 0; i < n; i++) {
        struct shot *t = &shots[i];
        t->number = i < n - 2 ? i : i + 7;
        t->history = i == 0 || i == n - 2 || i == anew ? 1 : t[-1].history + 1;
        picture(t->mip, t->number);
        t->motion = ref_frame((const uint8_t *const *)t->mip, t->want, t->history == 1);
        CHECK(t->motion == (t->history > 1), "%s: the reference, frame %d", what, i);
        shows += busy(t->want) == LSFG_NPU_L4_OUTS;
    }
    CHECK(shows >= n - 2 - (anew > 0), "%s: %ux%u: only %d of %d frames have something in every image", what, w, h, shows, n);
    ref_close();

    const lsfg_npu_host host = {.log = log_line};
    lsfg_npu_pipe *p = lsfg_npu_pipe_new(&host);
    lsfg_npu_pipe_set_connect(p, lsfg_npu_local_open, (void *)(uintptr_t)cfg);
    static lsfg_npu_xfer x[SHOTS];   /* (the worker's thread is never joined) */
    for (int i = 0; i < n; i++) fill(&x[i], shots[i].mip);
    const int r = up(p, &x[0]);
    CHECK(r == 1 && lsfg_npu_pipe_motion_ok(p) && lsfg_npu_pipe_gen_cap(p) == LSFG_NPU_GENS && !lsfg_npu_pipe_t2_ok(p) && !lsfg_npu_pipe_bac_ok(p), "%s: %ux%u not ready (%d): %s", what, w, h, r, last_line);
    if (r != 1 || !lsfg_npu_pipe_start(p)) return;
    dsp_slow_ms = overlap ? 20 : 0;
    for (int i = 0; i < n + overlap; i++) {
        if (i < n) {
            lsfg_npu_pipe_post(p, 0, (uint64_t)shots[i].number + 1, &x[i], 0, 20000, 0, 1 + i % 3);
            lsfg_npu_pipe_wait_put(p);
        }
        const int j = i - overlap;   /* the frame whose answer is due: its own results, though the next one is running */
        if (j < 0) continue;
        lsfg_npu_answer a;
        const struct shot *t = &shots[j];
        CHECK(lsfg_npu_pipe_join(p, &a) && a.ok && a.done.has_motion == (uint32_t)t->motion && a.done.history == (uint32_t)t->history && a.sets == t->motion, "%s: frame %d: ok %d, motion %u, history %u: %s", what, j, a.ok,
              a.done.has_motion, a.done.history, last_line);
        if (a.sets) compare(what, j);
        for (int k = 0; k < LSFG_NPU_L4_OUTS; k++) got[k][0] ^= 0x55;   /* (an image left from here would show) */
        lsfg_npu_pipe_mot_release(p, 0);
    }
    dsp_slow_ms = 0;
    lsfg_npu_pipe_close(p);
    settle();
    CHECK(!left() && !dsp_unit_wrong, "%s: left on the DSP: %d VTCM, %d pools, %d maps, %d votes; %d calls for the matrix unit in a wrong order", what, dsp_live_vtcm, dsp_live_pools, dsp_live_maps, dsp_live_votes, dsp_unit_wrong);
}
/* the same, with what became of the matrix unit: in how many frames it was locked */
static void with_unit(const void *blob, const lsfg_npu_local_config *cfg, uint32_t w, uint32_t h, int n, int locks, const char *said, const char *what) {
    const int before = dsp_unit_locks;
    session(blob, cfg, w, h, n, 0, what);
    CHECK(dsp_unit_locks - before == locks, "%s: the unit was locked %d times, not %d", what, dsp_unit_locks - before, locks);
    CHECK(strstr(unit_line, said), "%s: not \"%s\" but \"%s\"", what, said, unit_line);
    dsp_unit_no = 0; dsp_unit_wait_us = 20000000;
}

static int hello(const lsfg_npu_local_config *cfg, uint32_t w, uint32_t h, uint32_t model, lsfg_npu **out) {
    lsfg_npu *n = NULL;
    int r = 0;
    /* (two serving threads at a time: those of the connections before may not have ended yet) */
    for (int i = 0; i < 1000 && !(n = lsfg_npu_local_open((void *)(uintptr_t)cfg, w, h, model)) && errno == EBUSY; i++) usleep(2000);
    CHECK(n, "no connection: errno %d", errno);
    for (int i = 0; n && i < 1000 && !(r = lsfg_npu_ready(n)); i++) usleep(2000);
    if (out && r == 1) *out = n; else { lsfg_npu_close(n); settle(); }
    return r;
}
static void write_blob(const char *dir, const void *b, size_t n) {
    char path[300]; snprintf(path, sizeof path, "%s/lsfg4_params.bin", dir);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(b, 1, n, f) != n) { perror(path); exit(1); }
    fclose(f);
}

static void remove_params(const char *dir) {   /* the parameter file, and with a DLL the folder of its own it has there */
    char path[600];
    DIR *d = opendir(dir);
    for (struct dirent *e; d && (e = readdir(d));) {
        if (e->d_name[0] == '.') continue;
        snprintf(path, sizeof path, "%s/%s/lsfg4_params.bin", dir, e->d_name); unlink(path);
        snprintf(path, sizeof path, "%s/%s", dir, e->d_name); if (rmdir(path)) unlink(path);
    }
    if (d) closedir(d);
    CHECK(!rmdir(dir), "%s is not empty", dir);
}

int main(int argc, char **argv) {
    char dir[] = "/tmp/lsfg4-XXXXXX";
    if (!mkdtemp(dir)) { perror(dir); return 1; }
    static uint8_t blob[1 << 17], spoiled[1 << 17];
    size_t n = (size_t)made_up_blob(blob, 7);
    lsfg_npu_local_config cfg;
    lsfg_npu_local_config_init(&cfg);
    cfg.params_dir = dir; cfg.rpc = &transport; cfg.log = log_line;
    if (argc > 1) {
        FILE *f = fopen(argv[1], "rb");
        static uint8_t all[64 << 20];
        const size_t len = f ? fread(all, 1, sizeof all, f) : 0;
        if (f) fclose(f);
        if (len > 2 && !memcmp(all, "MZ", 2)) {
            uint8_t *made = NULL; char why[200] = "";
            CHECK(!lsfg_npu_l4_build(all, len, &made, &n, why, sizeof why), "%s", why);
            if (!made) return 1;
            memcpy(blob, made, n); free(made);
            cfg.dll_path = argv[1];
            char text[200];
            CHECK(lsfg_npu_local_check_dll_l4(&cfg, text, sizeof text), "%s", text);
        } else { CHECK(len == n, "%s: %zu bytes", argv[1], len); memcpy(blob, all, n); }
    }
    write_blob(dir, blob, n);

    /* sizes: DroidDeck's for 720p, 800p and 1080p outputs, odd ones, the smallest; mapped once, with every call, an older library */
    cfg.matrix_unit = 0;     /* (its stand-in takes its time: the larger sizes without) */
    session(blob, &cfg, 576, 324, 4, 0, "one at a time");
    session(blob, &cfg, 384, 216, 5, 1, "overlapped");
    extra = 64;
    session(blob, &cfg, 384, 240, 5, 1, "overlapped, other strides");
    extra = 0; cfg.matrix_unit = 1;
    session(blob, &cfg, 101, 75, 4, 0, "an odd size");
    session(blob, &cfg, 64, 64, 4, 1, "the smallest");
    dsp_hvx = 6;
    session(blob, &cfg, 163, 259, 4, 1, "six workers, upright");
    dsp_hvx = 4;
    cfg.map_static = 0;
    session(blob, &cfg, 320, 180, 4, 0, "mapped with every call");
    cfg.map_static = 1; no_fd_calls = 1;
    session(blob, &cfg, 320, 180, 4, 1, "a library without the mapped call");
    no_fd_calls = 0; dsp_vtcm_mb = 4; dsp_hvx = 6;
    session(blob, &cfg, 648, 480, 1, 0, "4 MB of VTCM");
    CHECK(dsp_workers == 5, "%d workers: six have no room there, five have", dsp_workers);
    dsp_vtcm_mb = 8; dsp_hvx = 4; dsp_threads_absent = 3;
    session(blob, &cfg, 200, 120, 4, 0, "one worker of four");
    dsp_threads_absent = 0;

    /* the matrix unit: the same images with it, without it, refused at each step, at a later frame, too late, and on another DSP */
    with_unit(blob, &cfg, 320, 180, 3, 5, "matrix unit used", "on the matrix unit");
    cfg.matrix_unit = 0;
    const int asked = dsp_unit_asked, votes = dsp_unit_votes;
    with_unit(blob, &cfg, 320, 180, 3, 0, "switched off", "the vector units alone");
    cfg.matrix_unit = 1; dsp_arch = 0x75;
    with_unit(blob, &cfg, 200, 120, 1, 0, "not checked", "another DSP");
    dsp_arch = 0x73; dsp_vtcm_mb = 4;
    with_unit(blob, &cfg, 200, 120, 1, 0, "not granted", "half of the VTCM");
    dsp_vtcm_mb = 8;
    CHECK(dsp_unit_asked == asked && dsp_unit_votes == votes, "the unit was asked for where it is not wanted");
    dsp_unit_no = UNIT_ATTRIBUTE; with_unit(blob, &cfg, 200, 120, 2, 0, "not granted", "no attribute");
    dsp_unit_no = UNIT_VOTE; with_unit(blob, &cfg, 200, 120, 2, 0, "not granted", "no power");
    dsp_unit_no = UNIT_ACQUIRE; with_unit(blob, &cfg, 200, 120, 2, 0, "not granted", "held by another");
    dsp_unit_no = UNIT_THREAD; with_unit(blob, &cfg, 200, 120, 2, 0, "not granted", "no thread for it");
    dsp_unit_no = UNIT_LOCK; dsp_unit_lock_no = 1; with_unit(blob, &cfg, 200, 120, 2, 0, "refused", "no lock");
    dsp_unit_no = UNIT_LOCK; dsp_unit_lock_no = 4; anew = 3; with_unit(blob, &cfg, 200, 120, 6, 3, "refused", "no lock for the fourth frame");
    dsp_unit_no = UNIT_SLOW; dsp_unit_lock_no = 3; anew = 2; with_unit(blob, &cfg, 200, 120, 5, 3, "in time", "a late lock for the third frame");
    dsp_unit_no = UNIT_SLOW; dsp_unit_lock_no = 1; anew = 0; with_unit(blob, &cfg, 64, 64, 0, 1, "in time", "closed under a late lock");
    anew = -1;

    /* what is mapped once gets its cache maintenance from the call: all of the inputs before it, all of the outputs after it */
    lsfg_npu *c = NULL; lsfg_npu_msg d;
    CHECK(hello(&cfg, 320, 180, LSFG_NPU_MODEL_4, &c) == 1, "%s", last_line);
    if (c) {
        const lsfg_npu_msg *L = lsfg_npu_layout(c);
        CHECK(L->plan == 1u << LSFG_NPU_PLAN_L4 && lsfg_npu_run(c, LSFG_NPU_PLAN_L4, 1, 20000, &d) && !d.has_motion && d.history == 1, "the first frame");
        const lsfg_npu_region *a = &L->l4_mip[lsfg_npu_l4_levels(320, 180) - 1], *z = &L->l4_out[LSFG_NPU_L4_OUTS - 1];
        CHECK(dsp_read.n >= a->off + (size_t)lsfg_npu_l4_pitch(a->w, 4) * a->h - L->l4_mip[0].off, "%zu bytes dropped", dsp_read.n);
        CHECK(dsp_wrote.n >= z->off + (size_t)lsfg_npu_l4_pitch(z->w, 1) * z->h - L->l4_out[0].off, "%zu bytes written back", dsp_wrote.n);
        CHECK(dsp_wrote.p - dsp_read.p == L->l4_out[0].off - L->l4_mip[0].off, "the regions' places");
        /* a frame none of whose workers came fails, and the one after it starts afresh */
        CHECK(lsfg_npu_run(c, LSFG_NPU_PLAN_L4, 2, 20000, &d) && d.has_motion && d.history == 2, "the second");
        dsp_threads_absent = 99;
        CHECK(!lsfg_npu_run(c, LSFG_NPU_PLAN_L4, 3, 20000, &d), "no worker came");
        dsp_threads_absent = 0;
        CHECK(lsfg_npu_run(c, LSFG_NPU_PLAN_L4, 4, 20000, &d) && !d.has_motion && d.history == 1, "after a failure");
        CHECK(lsfg_npu_run(c, LSFG_NPU_PLAN_L4, 5, 20000, &d) && d.has_motion, "and the next");
        /* LSFG 3.1's plans, and a timestamp, are not for this engine */
        CHECK(!lsfg_npu_run(c, LSFG_NPU_PLAN_MOTION, 6, 20000, &d) && !lsfg_npu_run(c, LSFG_NPU_PLAN_AGAIN, 6, 20000, &d), "another model's plan");
        CHECK(!lsfg_npu_send_ts(c, LSFG_NPU_PLAN_L4, 6, LSFG_NPU_TS(1, 3), 0, 0), "a timestamp");
        CHECK(lsfg_npu_run(c, LSFG_NPU_PLAN_L4, 6, 20000, &d) && d.history == 3, "still there");
        lsfg_npu_close(c); settle();
    }

    /* refused: sizes outside, a size that does not fit, a DSP without room, a model there is not, parameters that are not in order */
    CHECK(hello(&cfg, 63, 200, LSFG_NPU_MODEL_4, NULL) == -1 && hello(&cfg, 5000, 200, LSFG_NPU_MODEL_4, NULL) == -1, "sizes");
    CHECK(hello(&cfg, 320, 180, 9, NULL) == -1, "a model there is not");
    CHECK(hello(&cfg, 1920, 1080, LSFG_NPU_MODEL_4, NULL) == LSFG_NPU_READY_FLOW_MEMORY, "a size that does not fit: %s", last_line);
    dsp_vtcm_mb = 4;
    CHECK(hello(&cfg, 1280, 720, LSFG_NPU_MODEL_4, NULL) == LSFG_NPU_READY_FLOW_MEMORY, "nor this one in 4 MB: %s", last_line);
    dsp_vtcm_mb = 2;
    CHECK(hello(&cfg, 320, 180, LSFG_NPU_MODEL_4, NULL) == -1, "2 MB");
    dsp_vtcm_mb = 8;
    if (!cfg.dll_path) {
        for (int how = 0; how < 10; how++) {
            memcpy(spoiled, blob, n); spoil_blob(spoiled, how);
            write_blob(dir, spoiled, n);
            CHECK(hello(&cfg, 320, 180, LSFG_NPU_MODEL_4, NULL) == -1, "spoiled parameters (%d) were taken", how);
        }
        write_blob(dir, blob, n - 1);
        CHECK(hello(&cfg, 320, 180, LSFG_NPU_MODEL_4, NULL) == -1, "a short file");
        write_blob(dir, blob, n);
    }
    CHECK(!left() && !dsp_unit_wrong, "left on the DSP after the refusals");

    /* the self-test a device runs first, twice the same */
    static char text[2][8192];
    for (int i = 0; i < 2; i++) CHECK(lsfg_npu_local_selftest_l4(&cfg, 320, 180, 6, text[i], sizeof text[i]) == 0, "%s", text[i]);
    const char *s0 = strstr(text[0], "sums"), *s1 = strstr(text[1], "sums");
    CHECK(s0 && s1 && !strcmp(s0, s1) && strstr(text[0], "ok; a frame's call"), "%s%s", text[0], text[1]);
    CHECK(strstr(text[0], "; matrix unit in 6 of 6 frames, busy ") && strstr(text[0], "given up 0 times; sums"), "%s", text[0]);
    if (argc > 1) fputs(text[1], stdout);
    cfg.matrix_unit = 0;
    CHECK(lsfg_npu_local_selftest_l4(&cfg, 320, 180, 6, text[1], sizeof text[1]) == 0 && strstr(text[1], "; matrix unit not used (switched off); sums"), "%s", text[1]);
    s1 = strstr(text[1], "sums");
    CHECK(s0 && s1 && !strcmp(s0, s1), "%s%s", text[0], text[1]);
    cfg.matrix_unit = 1; dsp_unit_no = UNIT_LOCK; dsp_unit_lock_no = 3;
    CHECK(lsfg_npu_local_selftest_l4(&cfg, 320, 180, 6, text[1], sizeof text[1]) == 0 && strstr(text[1], "; matrix unit in 2 of 6 frames, busy ") && strstr(text[1], "given up 1 times; sums"), "%s", text[1]);
    dsp_unit_no = 0;
    CHECK(!left() && !dsp_unit_wrong, "left on the DSP after the self-tests");

    /* the DLL's reader: junk is refused, in the DLL and in what was kept of one */
    uint8_t *out = NULL; size_t len = 0; char why[200] = "";
    for (int i = 0; i < 64; i++) spoiled[i] = (uint8_t)hash((uint32_t)i, 3);
    CHECK(lsfg_npu_l4_build(spoiled, 64, &out, &len, why, sizeof why) == LSFG_NPU_PARAMS_EFORMAT && !out && why[0], "junk: %s", why);
    CHECK(lsfg_npu_l4_build(NULL, 0, &out, &len, NULL, 0) == LSFG_NPU_PARAMS_EARG && !lsfg_npu_l4_present(spoiled, 64) && !lsfg_npu_l4_present(NULL, 0), "nothing");
    CHECK(lsfg_npu_l4_check(blob, n - 1, spoiled, 64) && lsfg_npu_l4_check(blob, n, spoiled, 64) && lsfg_npu_l4_check(NULL, 0, spoiled, 64), "kept parameters of another DLL");

    remove_params(dir);
    printf("%d images compared, %d calls to the DSP, %d wrong\n", compared, invokes, bad);
    return bad != 0;
}
