// SPDX-License-Identifier: GPL-3.0-or-later
// The DSP's fd calls (dsp/thorflow_dsp.cpp, built here as it is) against a modelled data cache. A buffer the app maps
// once (fdop map) gets no cache maintenance from the driver: what an fd call writes reaches the app only by the call's
// own write-back, and what the app wrote reaches the engine only by the call's own invalidate. The engine behind the
// calls is a stand-in that writes the regions the real one writes, by the same rules (dsp/tf_flow.cpp): the motion
// images when gamma/delta run, the alpha halves on every call that is not TFR_GEN_ONLY (the first after TFR_RESET and
// every TFR_ALPHA_ONLY call included, which do not run gamma/delta), the masks when gamma/delta run; and it reports
// stats[TFR_ST_RAN] as the real one does. Tier 2 (frame_gen_fd) writes the generated frame, all of it, or the rows it
// reached when its generate stage fails part way. After every call: nothing the engine wrote is held only in the cache
// (the app would read what was there before), and the engine read the app's newest inputs.
// This checks the calls' cache maintenance, not the cache: a device run checks that (every output region filled
// before the first call and compared after each answer).
#include <malloc.h>   // (memalign, which tf_alloc uses)
#include "thorflow_dsp.cpp"
#include <stdio.h>
#include <vector>

static int bad;
#define CHECK(c, ...) do { if (!(c)) { printf("FAILED line %d: %s: ", __LINE__, #c); printf(__VA_ARGS__); printf("\n"); bad++; } } while (0)

// ---- the modelled cache: one shared buffer as the app sees it (mem) and as the DSP's data cache holds it (dsp, every
// line present); dirty marks the bytes the DSP wrote and has not written back
static const int FD = 42, FD_IMG = 43, FD_ROT = 44;
struct shared { std::vector<uint8_t> mem, dsp, dirty; };
static shared buf, img, img_rot;   // the flow's buffer (slot 0), Tier 2 images (slot 1), and rotated real output (slot 2)
static int lost;          // dirty bytes an invalidate dropped (data the engine wrote, lost)

static shared* which(uintptr_t a, size_t* at) {
  for (shared* b : {&buf, &img, &img_rot})
    if (a >= (uintptr_t)b->dsp.data() && a < (uintptr_t)b->dsp.data() + b->dsp.size()) { *at = a - (uintptr_t)b->dsp.data(); return b; }
  return nullptr;
}
static void dsp_write(uint8_t* p, size_t n, uint8_t v) {   // the engine's stores
  size_t at;
  shared* b = which((uintptr_t)p, &at);
  for (size_t i = 0; i < n; i++) { p[i] = (uint8_t)(v + i * 7); if (b) b->dirty[at + i] = 1; }
}
static size_t held(const shared& b) {   // dirty bytes not yet in memory
  size_t n = 0;
  for (size_t i = 0; i < b.dirty.size(); i++) n += b.dirty[i] && b.mem[i] != b.dsp[i];
  return n;
}
static void app_write(shared& b, size_t off, size_t n, uint8_t v) {   // the app's stores (memory only: the DSP's lines go stale)
  for (size_t i = 0; i < n; i++) b.mem[off + i] = (uint8_t)(v ^ i);
}
static uint64_t sum(const uint8_t* p, size_t n) { uint64_t s = 0; for (size_t i = 0; i < n; i++) s = s * 31 + p[i]; return s; }

extern "C" {
int qurt_mem_cache_clean(qurt_addr_t addr, qurt_size_t size, qurt_mem_cache_op_t op, qurt_mem_cache_type_t type) {
  size_t at;
  shared* b = which((uintptr_t)addr, &at);
  if (!b || type != QURT_MEM_DCACHE) return 0;
  const size_t end = at + size < b->dsp.size() ? at + size : b->dsp.size();
  for (size_t i = at; i < end; i++) {
    if (op == QURT_MEM_CACHE_FLUSH) { if (b->dirty[i]) b->mem[i] = b->dsp[i]; b->dirty[i] = 0; }
    else { if (b->dirty[i] && b->mem[i] != b->dsp[i]) lost++; b->dsp[i] = b->mem[i]; b->dirty[i] = 0; }
  }
  return 0;
}
unsigned long long qurt_sysclock_get_hw_ticks(void) { static unsigned long long t; return t += 19; }
unsigned long long qurt_get_core_pcycles(void) { static unsigned long long t; return t += 1000; }
int HAP_mmap_get(int fd, void** address, void* physical) {
  if (fd != FD && fd != FD_IMG && fd != FD_ROT) return AEE_EBADPARM;
  *address = fd == FD ? buf.dsp.data() : (fd == FD_IMG ? img.dsp.data() : img_rot.dsp.data());
  memset(physical, 0, 8);
  return 0;
}
int HAP_mmap_put(int fd) { return 0; }
int tf_engine_open(tf_engine** out, const int* cfg, int ncfg, const uint8_t* blob, int nblob, int64_t* info, int ninfo) { return AEE_EUNSUPPORTED; }
int tf_engine_run(tf_engine* e, const uint8_t* in, int in_len, uint8_t* out, int out_len, int64_t* st, int nst) { return AEE_EUNSUPPORTED; }
void tf_engine_close(tf_engine* e) {}
int tf_vtcm_release(tf_vtcm* v) { return 0; }
int tf_power(void* ctx, int mode, int64_t* rc_out) { return 0; }
int tf_bench_run(tf_session* s, int id, const int* args, int nargs, int64_t* res, int nres) { return AEE_EUNSUPPORTED; }
int tf_flow_run(tf_flow* f, tf_engine* e, const uint8_t* in, int in_len, uint8_t* out, int out_len, const int* offs, int noffs,
                int part, int64_t* st, int nst) { return AEE_EUNSUPPORTED; }
}

// ---- the stand-in engine (sizes of a small flow: 7 mip levels, 3 motion images, 14 alpha halves, 6 masks)
static const int MIP[7] = {4096, 1024, 256, 64, 16, 8, 4}, MOT = 2048, HALF[7] = {1024, 256, 64, 16, 8, 4, 4}, MASK[6] = {512, 128, 32, 8, 4, 4};
struct tf_flow { int hist, gen_ready, fail; uint64_t saw; uint8_t mark; };

extern "C" int tf_flow_run_frame(tf_flow* f, tf_engine* e, const uint8_t* in, int in_len, uint8_t* out, int out_len,
                                 const int* offs, int noffs, int flags, int64_t* st, int nst) {
  for (int i = 0; i < nst; i++) st[i] = 0;
  const bool gen_only = (flags & TFR_GEN_ONLY) != 0;
  f->saw = 0;
  for (int L = 0; L < 7 && !gen_only; L++) {   // the mips, as read
    if (offs[L] < 0 || offs[L] + MIP[L] > in_len) return TF_ERR_ARGS;
    f->saw = f->saw * 1000003u + sum(in + offs[L], (size_t)MIP[L]);
  }
  if (gen_only && (flags & (TFR_RESET | TFR_ALPHA_ONLY))) return TF_ERR_ARGS;
  if (gen_only && (!f->gen_ready || f->hist < 2)) return TF_ERR_STATE;
  if (flags & TFR_RESET) f->hist = 0;
  const bool gen = gen_only || (!(flags & TFR_ALPHA_ONLY) && f->hist >= 1);
  uint8_t* w[30] = {};
  int n[30] = {};
  for (int i = 0; i < 3; i++) if (gen) { n[7 + i] = MOT; if (offs[7 + i] < 0 || offs[7 + i] + MOT > out_len) return TF_ERR_ARGS; w[7 + i] = out + offs[7 + i]; }
  for (int k = 0; k < 14; k++) {
    const int o = offs[10 + k];
    if (o < 0 || gen_only) continue;
    n[10 + k] = HALF[k / 2];
    if (o + n[10 + k] > out_len) return TF_ERR_ARGS;
    w[10 + k] = out + o;
  }
  for (int k = 0; k < 6; k++) {
    const int o = offs[24 + k];
    if (o < 0 || !gen || gen_only) continue;
    n[24 + k] = MASK[k];
    if (o + n[24 + k] > out_len) return TF_ERR_ARGS;
    w[24 + k] = out + o;
  }
  f->mark++;
  for (int i = 0; i < 30; i++) if (w[i]) dsp_write(w[i], (size_t)n[i], (uint8_t)(f->mark * 13 + i));
  if (f->fail) { f->hist = 0; f->gen_ready = 0; return TF_ERR_HVX; }   // a call that fails after part of its stores
  if (!gen_only) f->hist = f->hist >= 2 ? 2 : f->hist + 1;
  f->gen_ready = gen;
  st[TFR_ST_RAN] = gen;
  st[TFR_ST_HISTORY] = f->hist;
  return 0;
}

extern "C" int tf_flow_run_frame_gen(tf_flow* f, tf_engine* e, const uint8_t* prev, int prev_stride, const uint8_t* cur, int cur_stride,
                                     uint8_t* out, int out_stride, int img_w, int img_h, uint32_t ris_f32, int flags, int64_t* st, int nst) {
  return tf_flow_run_frame_gen_ex(f, e, prev, prev_stride, cur, cur_stride, out, out_stride, img_w, img_h, ris_f32, flags, 0, nullptr, 0, st, nst, nullptr);
}

extern "C" int tf_flow_run_frame_gen_ex(tf_flow* f, tf_engine* e, const uint8_t* prev, int prev_stride, const uint8_t* cur, int cur_stride,
                                        uint8_t* out, int out_stride, int img_w, int img_h, uint32_t ris_f32, int flags,
                                        int out_rot, uint8_t* real_rot, int real_rot_stride, int64_t* st, int nst, int* out_flushed_mask) {
  (void)e; (void)ris_f32;
  if (out_flushed_mask) *out_flushed_mask = 0;
  for (int i = 0; i < nst; i++) st[i] = 0;
  const bool do_gen = (flags & TFG_DO_GENERATE) != 0, gen_only = (flags & TFR_GEN_ONLY) != 0;
  const bool bac_t1 = (flags & TFG_BAC_TIER1_ONLY) != 0;
  if (bac_t1) {
    const int qw = img_w >> 2, qh = img_h >> 2;
    f->saw = cur ? sum(cur, (size_t)cur_stride * qh) : 0;
    if (out) dsp_write(out, (size_t)out_stride * qh, (uint8_t)++f->mark);
    st[TFR_ST_RAN] = 1;
    (void)qw;
    return 0;
  }
  if (gen_only && (!f->gen_ready || f->hist < 2)) return TF_ERR_STATE;
  f->saw = cur ? sum(cur, (size_t)cur_stride * img_h) : 0;
  if (prev) f->saw = f->saw * 1000003u + sum(prev, (size_t)prev_stride * img_h);
  if (flags & TFR_RESET) f->hist = 0;
  const bool gen = gen_only || (!(flags & TFR_ALPHA_ONLY) && f->hist >= 1);
  if (!gen_only) f->hist = f->hist >= 2 ? 2 : f->hist + 1;
  f->gen_ready = gen;
  st[TFR_ST_RAN] = gen;
  if (out_rot && (flags & TFG_DO_MIPMAPS) && real_rot) {
    dsp_write(real_rot, (size_t)real_rot_stride * img_w, (uint8_t)++f->mark);
  }
  if (do_gen && gen) {   // the generated frame (the motion stays in VTCM)
    const size_t n = (size_t)out_stride * (out_rot ? (size_t)img_w : (size_t)img_h);
    // a generate stage that fails part way (TF_ERR_HVX from its pool), as the real one can: the flow before it has
    // run, so history, gen_ready and stats[TFR_ST_RAN] stand as they do in dsp/tf_flow.cpp, and the rows it reached
    // are written
    if (f->fail) { dsp_write(out, n / 2, (uint8_t)++f->mark); return TF_ERR_HVX; }
    dsp_write(out, n, (uint8_t)++f->mark);
  }
  return 0;
}

// LSFG 4's: reads the span of its inputs, writes every byte of its outputs, or half of them when it fails
struct tf_lsfg4 { int fail; uint64_t saw; uint8_t mark; };
extern "C" int tf_lsfg4_run(tf_lsfg4* f, tf_engine*, const uint8_t* in, int in_len, uint8_t* out, int out_len, const int*, int noffs, int,
                            int64_t* st, int nst) {
  for (int i = 0; i < nst; i++) st[i] = 0;
  if (noffs != TFL_OFFS_N) return TF_ERR_ARGS;
  f->saw = sum(in, (size_t)in_len);
  dsp_write(out, (size_t)(f->fail ? out_len / 2 : out_len), (uint8_t)(++f->mark * 29));
  return f->fail ? TF_ERR_HVX : 0;
}

// ---- the app's side: the layout and spans of host/lsfg_npu_local.c (inputs, a page, then the outputs; 128-byte slots)
enum plan { FULL, MOTION, PRE, AGAIN };
static int mip_off[7], mot_off[3], half_off[14], mask_off[6];
static size_t in_lo, in_hi, out_lo, motion_hi, out_hi;
static void layout(void) {
  size_t off = 0;
  for (int L = 0; L < 7; L++) { mip_off[L] = (int)off; off += (MIP[L] + 127) & ~127; }
  in_lo = 0; in_hi = (size_t)mip_off[6] + MIP[6];
  off = (off + 4096 + 4095) & ~(size_t)4095;
  out_lo = off;
  for (int i = 0; i < 3; i++) { mot_off[i] = (int)off; off += (MOT + 127) & ~127; }
  motion_hi = (size_t)mot_off[2] + MOT;
  for (int k = 0; k < 14; k++) { half_off[k] = (int)off; off += (HALF[k / 2] + 127) & ~127; }
  for (int k = 0; k < 6; k++) { mask_off[k] = (int)off; off += (MASK[k] + 127) & ~127; }
  out_hi = (size_t)mask_off[5] + MASK[5];
  const size_t size = off + 4096;
  buf.mem.assign(size, 0xA5); buf.dsp.assign(size, 0xA5); buf.dirty.assign(size, 0);   // the app's fill, before the first call
}

// One frun_fd call as run_frame_fd makes it; returns its rc and the stats
static tf_session* S0;
static tf_flow flow;
static int frame_no;
static int call(plan p, int flags, int64_t* st) {
  const bool gen_only = p == AGAIN, lean = p == MOTION || p == AGAIN;
  if (!gen_only)   // the app's new frame: its mips, written by the app
    for (int L = 0; L < 7; L++) app_write(buf, (size_t)mip_off[L], (size_t)MIP[L], (uint8_t)(++frame_no * 3 + L));
  const size_t lo = out_lo, hi = lean ? motion_hi : out_hi;
  int offs[TFR_OFFS_N];
  for (int i = 0; i < TFR_OFFS_N; i++) offs[i] = -1;
  for (int L = 0; L < 7 && !gen_only; L++) offs[L] = mip_off[L] - (int)in_lo;
  for (int i = 0; i < 3; i++) offs[7 + i] = mot_off[i] - (int)lo;
  for (int k = 0; k < 14 && !lean; k++) offs[10 + k] = half_off[k] - (int)lo;
  for (int k = 0; k < 6 && !lean; k++) offs[24 + k] = mask_off[k] - (int)lo;
  flags |= p == PRE ? TFR_ALPHA_ONLY : 0;
  flags |= gen_only ? TFR_GEN_ONLY : 0;
  return thorflow_frun_fd((remote_handle64)(uintptr_t)S0, gen_only ? -1 : 0, gen_only ? 0 : (int)in_lo, gen_only ? 0 : (int)(in_hi - in_lo),
                          0, (int)lo, (int)(hi - lo), offs, TFR_OFFS_N, flags, (int64*)st, TFF_ST_N);
}
static uint64_t inputs_now(void) {   // what the engine should have read: the app's newest mips
  uint64_t s = 0;
  for (int L = 0; L < 7; L++) s = s * 1000003u + sum(buf.mem.data() + mip_off[L], (size_t)MIP[L]);
  return s;
}

int main(void) {
  layout();
  remote_handle64 h = 0;
  CHECK(thorflow_open("", &h) == 0, "open");
  S0 = S(h);
  tf_engine eng;
  memset(&eng, 0, sizeof eng);
  eng.cfg[TFE_CFG_PIPELINE] = TFE_PIPE_FRAME;
  eng.flow = &flow;
  S0->eng = &eng;
  int64 res[4];
  CHECK(thorflow_fdop(h, 0, 0, FD, (int)buf.mem.size(), 0, res, 4) == 0, "slot 0 map");

  // The calls of a session, as the app's service makes them (net_run_frame, net_run_again): each line is one call
  struct step { const char* what; plan p; int flags; int fail; int ran; };
  const step steps[] = {
      {"FULL, the session's first frame (TFR_RESET: alpha only, no gamma/delta)", FULL, TFR_RESET, 0, 0},
      {"FULL, the second frame", FULL, 0, 0, 1},
      {"AGAIN at 2/3", AGAIN, TFR_TS(2, 3), 0, 1},
      {"FULL, the third frame", FULL, 0, 0, 1},
      {"FULL after a gap in the frame numbers (TFR_RESET)", FULL, TFR_RESET, 0, 0},
      {"FULL, the frame after it", FULL, 0, 0, 1},
      {"PRE (TFR_ALPHA_ONLY)", PRE, 0, 0, 0},
      {"PRE again", PRE, 0, 0, 0},
      {"MOTION after a reset (writes nothing)", MOTION, TFR_RESET, 0, 0},
      {"MOTION", MOTION, 0, 0, 1},
      {"AGAIN at 2/3 after MOTION", AGAIN, TFR_TS(2, 3), 0, 1},
      {"FULL that fails after part of its stores", FULL, 0, 1, 0},
      {"FULL after the failed call (TFR_RESET)", FULL, TFR_RESET, 0, 0},
  };
  for (const step& c : steps) {
    int64_t st[TFF_ST_N];
    flow.fail = c.fail;
    const int rc = call(c.p, c.flags, st);
    flow.fail = 0;
    CHECK((rc == 0) == !c.fail, "%s: rc %d", c.what, rc);
    CHECK(st[TFR_ST_RAN] == c.ran, "%s: RAN %lld", c.what, (long long)st[TFR_ST_RAN]);
    const size_t left = held(buf);
    CHECK(left == 0, "%s: %zu bytes the engine wrote are still only in the DSP's cache when the call returns", c.what, left);
    if (c.p != AGAIN) CHECK(flow.saw == inputs_now(), "%s: the engine read stale inputs", c.what);
    CHECK(lost == 0, "%s: an invalidate dropped %d bytes the engine wrote", c.what, lost);
    for (size_t i = 0; i < buf.dirty.size(); i++) if (buf.dirty[i]) { buf.mem[i] = buf.dsp[i]; buf.dirty[i] = 0; }   // (each step on its own)
  }

  // Tier 2 (frame_gen_fd): images in slot 1, the generated frame written back when asked; what a call does not
  // generate it does not write. Also exercises out_rot=1/3 with portrait out + real_rot in slot 2.
  const int W = 16, H = 8, STRIDE = 64, IMG = STRIDE * H;
  const int ROT_STRIDE = 32;   // portrait width = H = 8 -> 32B/row, 16 rows -> 512B == IMG
  img.mem.assign(4 * IMG, 0xA5); img.dsp.assign(4 * IMG, 0xA5); img.dirty.assign(4 * IMG, 0);
  img_rot.mem.assign(IMG, 0xA5); img_rot.dsp.assign(IMG, 0xA5); img_rot.dirty.assign(IMG, 0);
  CHECK(thorflow_fdop(h, 0, 1, FD_IMG, 4 * IMG, 0, res, 4) == 0, "slot 1 map");
  CHECK(thorflow_fdop(h, 0, 2, FD_ROT, IMG, 0, res, 4) == 0, "slot 2 map");
  flow.hist = 0; flow.gen_ready = 0;
  struct t2 { const char* what; int flags; int prev; int out; int rot; int rrot; int ran; int fail; };
  const int GEN = TFG_DO_MIPMAPS | TFG_DO_GENERATE | TFG_CACHE_INV_CUR | TFG_CACHE_INV_PREV;
  const t2 t2s[] = {
      {"Tier 2, the first frame (mipmaps, flow; nothing generated)", TFR_RESET | TFG_DO_MIPMAPS | TFG_CACHE_INV_CUR, -1, -1, 0, -1, 0, 0},
      {"Tier 2, a generated frame", GEN | TFG_CACHE_FLUSH_OUT, 0, 2 * IMG, 0, -1, 1, 0},
      {"Tier 2, AGAIN at 2/3", TFR_GEN_ONLY | TFG_DO_GENERATE | TFG_CACHE_FLUSH_OUT | TFR_TS(2, 3), 0, 3 * IMG, 0, -1, 1, 0},
      {"Tier 2, a frame whose generate stage fails part way", GEN | TFG_CACHE_FLUSH_OUT, 0, 2 * IMG, 0, -1, 1, 1},
      {"Tier 2, the first frame after the failed call (TFR_RESET)", TFR_RESET | TFG_DO_MIPMAPS | TFG_CACHE_INV_CUR, -1, -1, 0, -1, 0, 0},
      {"Tier 2, the frame after it", GEN | TFG_CACHE_FLUSH_OUT, 0, 2 * IMG, 0, -1, 1, 0},
      {"Tier 2, AGAIN whose generate stage fails part way", TFR_GEN_ONLY | TFG_DO_GENERATE | TFG_CACHE_FLUSH_OUT | TFR_TS(2, 3), 0, 3 * IMG, 0, -1, 1, 1},
      {"Tier 2, a generated frame without TFG_CACHE_FLUSH_OUT", GEN, 0, 2 * IMG, 0, -1, 1, 0},
      {"Tier 2 rotated, first frame (real_rot written and flushed)", TFR_RESET | TFG_DO_MIPMAPS | TFG_CACHE_INV_CUR, -1, -1, 1, 2, 0, 0},
      {"Tier 2 rotated, generated frame + real_rot", GEN | TFG_CACHE_FLUSH_OUT, 0, 2 * IMG, 1, 2, 1, 0},
      {"Tier 2 rotated, AGAIN at 2/3", TFR_GEN_ONLY | TFG_DO_GENERATE | TFG_CACHE_FLUSH_OUT | TFR_TS(2, 3), 0, 3 * IMG, 1, -1, 1, 0},
      {"Tier 2 rotated, generate fails part way (real_rot still flushed)", GEN | TFG_CACHE_FLUSH_OUT, 0, 2 * IMG, 3, 2, 1, 1},
  };
  int cur = IMG;
  for (const t2& c : t2s) {
    if (!(c.flags & TFR_GEN_ONLY)) app_write(img, (size_t)cur, IMG, (uint8_t)(++frame_no));
    int a[TFG_ARGS_N] = {};
    a[TFG_ARG_FLAGS] = c.flags;
    a[TFG_ARG_PREV_SLOT] = c.prev < 0 ? -1 : 1; a[TFG_ARG_PREV_OFF] = c.prev < 0 ? 0 : c.prev; a[TFG_ARG_PREV_STRIDE] = STRIDE;
    a[TFG_ARG_CUR_SLOT] = 1; a[TFG_ARG_CUR_OFF] = cur; a[TFG_ARG_CUR_STRIDE] = STRIDE;
    a[TFG_ARG_OUT_SLOT] = c.out < 0 ? -1 : 1; a[TFG_ARG_OUT_OFF] = c.out < 0 ? 0 : c.out; a[TFG_ARG_OUT_STRIDE] = c.rot ? ROT_STRIDE : STRIDE;
    a[TFG_ARG_IMG_W] = W; a[TFG_ARG_IMG_H] = H;
    a[TFG_ARG_OUT_ROT] = c.rot;
    a[TFG_ARG_REAL_ROT_SLOT] = c.rrot;
    a[TFG_ARG_REAL_ROT_STRIDE] = c.rrot >= 0 ? ROT_STRIDE : 0;
    int64_t st[TFF_ST_N];
    flow.fail = c.fail;
    const int rc = thorflow_frame_gen_fd(h, a, TFG_ARGS_N, (int64*)st, TFF_ST_N);
    flow.fail = 0;
    CHECK((rc == 0) == !c.fail && st[TFR_ST_RAN] == c.ran, "%s: rc %d, RAN %lld", c.what, rc, (long long)st[TFR_ST_RAN]);
    const size_t left = held(img) + held(img_rot);
    CHECK(left == 0, "%s: %zu bytes the engine wrote are still only in the DSP's cache when the call returns", c.what, left);
    uint64_t want = sum(img.mem.data() + cur, IMG);
    if (c.prev >= 0) want = want * 1000003u + sum(img.mem.data() + c.prev, IMG);
    CHECK(flow.saw == want, "%s: the engine read stale images", c.what);
    CHECK(lost == 0, "%s: an invalidate dropped %d bytes the engine wrote", c.what, lost);
    for (size_t i = 0; i < img.dirty.size(); i++) if (img.dirty[i]) { img.mem[i] = img.dsp[i]; img.dirty[i] = 0; }   // (each step on its own)
    for (size_t i = 0; i < img_rot.dirty.size(); i++) if (img_rot.dirty[i]) { img_rot.mem[i] = img_rot.dsp[i]; img_rot.dirty[i] = 0; }
  }
  // Tier 1 BacterIA (TFG_BAC_TIER1_ONLY): packed quarter-res cur (5B/qpx) -> w4 U8 out (1B/qpx), both cache-maintained.
  {
    const int qw = W >> 2, qh = H >> 2;
    const size_t in_b = (size_t)qw * 5u * qh, out_b = (size_t)qw * qh;
    app_write(img, 0, in_b, 0x5A);
    int a[TFG_ARGS_N] = {};
    a[TFG_ARG_FLAGS] = TFG_BAC_TIER1_ONLY | TFG_CACHE_INV_CUR | TFR_RESET;
    a[TFG_ARG_PREV_SLOT] = -1;
    a[TFG_ARG_CUR_SLOT] = 1; a[TFG_ARG_CUR_OFF] = 0; a[TFG_ARG_CUR_STRIDE] = qw * 5;
    a[TFG_ARG_OUT_SLOT] = 1; a[TFG_ARG_OUT_OFF] = 2 * IMG; a[TFG_ARG_OUT_STRIDE] = qw;
    a[TFG_ARG_IMG_W] = W; a[TFG_ARG_IMG_H] = H;
    int64_t st[TFF_ST_N];
    const int rc = thorflow_frame_gen_fd(h, a, TFG_ARGS_N, (int64*)st, TFF_ST_N);
    CHECK(rc == 0 && st[TFR_ST_RAN] == 1, "Tier 1 BacterIA: rc %d RAN %lld", rc, (long long)st[TFR_ST_RAN]);
    CHECK(held(img) == 0, "Tier 1 BacterIA: %zu dirty bytes not flushed", held(img));
    CHECK(flow.saw == sum(img.mem.data(), in_b), "Tier 1 BacterIA: stale packed input");
    CHECK(lost == 0, "Tier 1 BacterIA: invalidate dropped %d bytes", lost);
    (void)out_b;
  }
  // LSFG 4's frames (frun_fd again, slot 0): the pyramid read as the app wrote it, the results written back, after a failure too
  {
    tf_lsfg4 l4 = {};
    eng.flow = nullptr; eng.l4 = &l4;
    eng.cfg[TFE_CFG_PIPELINE] = TFE_PIPE_LSFG4;
    int offs[TFL_OFFS_N] = {};
    const int out_at = (int)out_lo, out_n = (int)(out_hi - out_lo);
    for (int k = 0; k < 4; k++) {
      int64_t st[TFF_ST_N];
      l4.fail = k == 2;
      app_write(buf, 0, in_hi, (uint8_t)(0x31 + k));
      const int rc = thorflow_frun_fd(h, 0, 0, (int)in_hi, 0, out_at, out_n, offs, TFL_OFFS_N, k ? 0 : TFR_RESET, (int64*)st, TFF_ST_N);
      CHECK((rc == 0) == !l4.fail, "LSFG 4, frame %d: rc %d", k, rc);
      CHECK(l4.saw == sum(buf.mem.data(), in_hi), "LSFG 4, frame %d: stale inputs", k);
      CHECK(held(buf) == 0 && lost == 0, "LSFG 4, frame %d: %zu bytes not written back, %d lost", k, held(buf), lost);
    }
    eng.l4 = nullptr;
  }
  S0->eng = nullptr;
  CHECK(thorflow_close(h) == 0, "close");
  printf("%d\n", bad);
  return bad != 0;
}
