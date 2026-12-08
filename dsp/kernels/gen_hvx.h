// SPDX-License-Identifier: GPL-3.0-or-later
// gen_hvx.h -- LSFG 256_generate (warped 4-tap softmax RGBA8 synthesis) for Hexagon HVX 128B and host C++.
//
// Exact semantics of 256_generate:
//   Inputs: prev (Input1), cur (Input2) linear RGBA8 (img_w x img_h, arbitrary byte strides),
//           outg (Input3, planar U16, scale 1/256, zero 32768),
//           outda (Input4, planar U16, scale 1/256, zero 32768),
//           outdb (Input5, planar U16, scale 1/1024, zero 32768),
//           timestamp t in [0, 1], resolution_inv_scale ris.
//   Architecture:
//     - Uses a contiguous VTCM scratch arena (gen_vtcm_off..TOTAL) without touching persistent flow pyramids or masks.
//     - Power-of-2 rolling VTCM rings for prev, cur, and pair-packed outdb logits: every input row is read from DDR
//       at most once (1.0x DDR traffic) while supporting branchless CLAMP_TO_BORDER and HVX 32-bit vgather.w.
//     - Any pixel whose warped coordinate lands outside the loaded VTCM window falls back per-lane to an exact
//       bit-identical scalar DDR sampler (zero clipping for arbitrary motion vectors).
//     - Zero libm calls (inline Q15 degree-4 minimax exp2 + Newton-Raphson reciprocal).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef __hexagon__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

namespace tf_gen {

constexpr int GEN_MAX_STRIPS = 512;
constexpr int GEN_MAX_PHASES = GEN_MAX_STRIPS * 2;

static inline size_t round128(size_t n) { return (n + 127u) & ~(size_t)127u; }
static inline int round64_i(int n) { return (n + 63) & ~63; }

static inline int floor_i(float x) {
  const int i = (int)x;
  return (x < (float)i) ? (i - 1) : i;
}

static inline int clamp_i(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

#ifdef __hexagon__
static inline void l2fetch_row(const void* p, uint32_t stride, uint32_t width, uint32_t rows) {
  if (!p || !width || !rows) return;
  const uint64_t ctl = ((uint64_t)stride << 32) | ((uint64_t)(width > 65535u ? 65535u : width) << 16) | rows;
  __asm__ __volatile__("l2fetch(%0,%1)" : : "r"(p), "r"(ctl) : "memory");
}

static inline HVX_Vector mul_hi_w(HVX_Vector a, HVX_Vector m) {
  HVX_VectorPair p = Q6_W_vmpye_VwVuh(a, m);
  p = Q6_W_vmpyoacc_WVwVh(p, a, m);
  return Q6_V_hi_W(p);
}
#endif

// Exact scalar Q15 exp(dx) for dx = dx_q10 / 1024 <= 0 (returns 0..32768).
// Bit-identical to the HVX vectorized path below.
static inline int32_t exp_neg_q15_scalar(int32_t dx_q10) {
  if (dx_q10 > 0) dx_q10 = 0;
  if (dx_q10 < -16384) dx_q10 = -16384;
  // log2(e) * 65536 = 94548 = 65536 + 29012
  const int32_t sum = (dx_q10 << 16) + dx_q10 * 29012;
  const int32_t z_q16 = sum >> 10;
  const int32_t n = z_q16 >> 16;   // <= 0
  int32_t k = -n;
  if (k > 31) k = 31;
  const int32_t u = (z_q16 & 0xFFFF) >> 1;  // Q15 fraction in [0, 32767]
  int32_t p = ((356 * u) >> 15) + 1829;
  p = ((p * u) >> 15) + 7869;
  p = ((p * u) >> 15) + 22713;
  p = ((p * u) >> 15) + 32768;
  return p >> k;
}

#ifdef __hexagon__
// Vectorized Q15 exp(dx) for 32 lanes of dx_q10 <= 0 (returns 0..32768 per lane).
static inline HVX_Vector exp_neg_q15_hvx(HVX_Vector dx_q10) {
  const HVX_Vector zero = Q6_V_vzero();
  const HVX_Vector c_min = Q6_V_vsplat_R(-16384);
  dx_q10 = Q6_Vw_vmin_VwVw(dx_q10, zero);
  dx_q10 = Q6_Vw_vmax_VwVw(dx_q10, c_min);
  const HVX_Vector prod = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(dx_q10, 16), Q6_Vw_vmpyie_VwVuh(dx_q10, Q6_V_vsplat_R(29012)));
  const HVX_Vector z_q16 = Q6_Vw_vasr_VwR(prod, 10);
  const HVX_Vector n = Q6_Vw_vasr_VwR(z_q16, 16);
  const HVX_Vector k = Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(zero, n), Q6_V_vsplat_R(31));
  const HVX_Vector u = Q6_Vuw_vlsr_VuwR(Q6_V_vand_VV(z_q16, Q6_V_vsplat_R(0xFFFF)), 1);
  HVX_Vector p = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(356), u), 15), Q6_V_vsplat_R(1829));
  p = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_Vw_vmpyie_VwVuh(p, u), 15), Q6_V_vsplat_R(7869));
  p = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_Vw_vmpyie_VwVuh(p, u), 15), Q6_V_vsplat_R(22713));
  p = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_Vw_vmpyie_VwVuh(p, u), 15), Q6_V_vsplat_R(32768));
  return Q6_Vw_vasr_VwVw(p, k);
}
#endif

// Exact scalar Newton-Raphson Q13 weight normalization (bit-identical to HVX path).
static inline void norm_weights_q13_scalar(const int32_t wt[4], int32_t a[4]) {
  const int32_t denom = wt[0] + wt[1] + wt[2] + wt[3];
  if (denom <= 0) {
    a[0] = a[1] = a[2] = a[3] = 0;
    return;
  }
  const uint32_t du = (uint32_t)denom;
  int lz = 0;
  for (uint32_t b = 0x80000000u; b && !(du & b); b >>= 1) lz++;
  const int s = lz - 1;
  const int32_t x_q31 = (int32_t)(du << s);
  int32_t y = (int32_t)0x5D413CCDu - (x_q31 >> 1);
  for (int it = 0; it < 2; it++) {
    const int32_t xy = (int32_t)(((int64_t)x_q31 * (int64_t)y) >> 32);
    const int32_t err = 0x20000000 - xy;
    y = (int32_t)(((int64_t)y * (int64_t)err) >> 32) << 4;
  }
  const int shift = 30 - s;
  const int32_t half = (shift > 0) ? (1 << (shift - 1)) : 0;
  for (int k = 0; k < 4; k++) {
    const int32_t p = (int32_t)(((int64_t)(wt[k] << 15) * (int64_t)y) >> 32);
    int32_t ak = (p + half) >> shift;
    if (ak > 8192) ak = 8192;
    if (ak < 0) ak = 0;
    a[k] = ak;
  }
}

struct GenStrip {
  int sy0, sy1;           // output rows [sy0, sy1)
  int win_y0, win_y1;     // prev/cur window loaded in VTCM [win_y0, win_y1)
  int load_y0, load_y1;   // new prev/cur rows to copy for this strip
  int db_y0, db_y1;       // outdb window loaded in VTCM [db_y0, db_y1)
  int db_load0, db_load1; // new outdb rows to copy for this strip
};

struct GenPhase {
  volatile int next;
  volatile int done;
  int total;
};

struct GenCtx {
  // Inputs & outputs
  const uint8_t* prev;
  const uint8_t* cur;
  uint8_t* out;
  int prev_stride, cur_stride, out_stride;
  int img_w, img_h;
  const uint8_t* outg;    // planar U16 (+MARGIN already applied by caller), row stride 4*ps16
  const uint8_t* outda;
  const uint8_t* outdb;
  int ow, oh, ps16;
  int threads;
  // Motion & timestamp constants
  int32_t scale_a_q;      // Q(sh_a) multiplier for RIS * 2*t
  int32_t scale_b_q;      // Q(sh_b) multiplier for RIS * 2*(1-t)
  int sh_a, sh_b;
  int32_t rx_q28, ry_q28; // round(ow * 2^28 / img_w), round(oh * 2^28 / img_h)
  int32_t t1_q15, t2_q15; // round((1-t)*32768), 32768 - t1_q15
  // VTCM layout
  uint8_t* prev_ring;
  uint8_t* cur_ring;
  uint8_t* db_ring[4];
  int R, R_db;            // power-of-2 ring heights
  int img_rsw, db_rsw;    // byte row strides in VTCM
  uint32_t img_region;    // (R + 1) * img_rsw - 1
  uint32_t db_region;     // (R_db + 1) * db_rsw - 1
  int core_h, halo;
  int n_strips;
  // Shared horizontal upsample tables for g/d in VTCM
  int w_p64, ow_p64;
  int n_xchunks;          // w_p64 / 64
  uint16_t* gx_off0;
  uint16_t* gx_off1;
  uint16_t* gx_w0;
  uint16_t* gx_w1;
  uint16_t* gx_base;      // per-64px chunk: base source index in vg/vd
  uint8_t* gx_span;       // per-64px chunk: max relative index + 1 (<= 64 => vlut16 fast path)
  uint8_t* gx_lut_idx;    // per-64px chunk (128 B): interleaved [i0-base, i1-base] for vlut16
  // Per-worker VTCM scratch
  uint8_t* work_base;
  size_t work_stride;
  size_t vg_off, vd_off, gd_off, gdh_off;
  // Strip schedule and lock-free phase machine
  GenStrip strips[GEN_MAX_STRIPS];
  GenPhase phases[GEN_MAX_PHASES];
  int n_phases;
  volatile int cur_phase;
};

static inline void compute_scale_q(float val, int32_t& q_out, int& sh_out) {
  int sh = 14;
  while (sh > 2 && val * (float)(1 << sh) > 32767.0f) sh--;
  int32_t q = (int32_t)(val * (float)(1 << sh) + 0.5f);
  if (q > 32767) q = 32767;
  if (q < 0) q = 0;
  q_out = q;
  sh_out = sh;
}

static inline bool gen_ctx_init(GenCtx& C,
                                const uint8_t* prev, int prev_stride,
                                const uint8_t* cur, int cur_stride,
                                uint8_t* out, int out_stride,
                                int img_w, int img_h,
                                const uint8_t* outg, const uint8_t* outda, const uint8_t* outdb,
                                int ow, int oh, int ps16,
                                float t, float ris,
                                uint8_t* vtcm, size_t vtcm_bytes, int threads) {
  if (!prev || !cur || !out || !outg || !outda || !outdb || !vtcm) return false;
  if (img_w < 1 || img_h < 1 || ow < 1 || oh < 1 || threads < 1) return false;
  if (img_w > 8192 || img_h > 8192 || ow > img_w * 7 || oh > img_h * 7) return false;
  if (prev_stride < img_w * 4 || cur_stride < img_w * 4 || out_stride < img_w * 4) return false;
  if (!(ris > 0.0f) || !(t >= 0.0f && t <= 1.0f)) return false;

  memset(&C, 0, sizeof(C));
  C.prev = prev; C.cur = cur; C.out = out;
  C.prev_stride = prev_stride; C.cur_stride = cur_stride; C.out_stride = out_stride;
  C.img_w = img_w; C.img_h = img_h;
  C.outg = outg; C.outda = outda; C.outdb = outdb;
  C.ow = ow; C.oh = oh; C.ps16 = ps16;
  C.threads = threads;

  compute_scale_q(ris * 2.0f * t, C.scale_a_q, C.sh_a);
  compute_scale_q(ris * 2.0f * (1.0f - t), C.scale_b_q, C.sh_b);
  C.rx_q28 = (int32_t)(((double)ow * 268435456.0) / (double)img_w + 0.5);
  C.ry_q28 = (int32_t)(((double)oh * 268435456.0) / (double)img_h + 0.5);
  C.t1_q15 = clamp_i((int)((1.0f - t) * 32768.0f + 0.5f), 0, 32768);
  C.t2_q15 = 32768 - C.t1_q15;

  C.w_p64 = round64_i(img_w);
  C.ow_p64 = round64_i(ow);
  C.n_xchunks = C.w_p64 >> 6;

  const uintptr_t aligned = ((uintptr_t)vtcm + 127u) & ~(uintptr_t)127u;
  const size_t align_pad = (size_t)(aligned - (uintptr_t)vtcm);
  if (align_pad >= vtcm_bytes) return false;
  uint8_t* p = (uint8_t*)aligned;
  size_t rem = vtcm_bytes - align_pad;

  // 1. Shared horizontal upsample tables for g/d (plus vlut16 per-64px index tables)
  const size_t gx_b = round128((size_t)C.w_p64 * 2u);
  const size_t gx_meta_b = round128((size_t)C.n_xchunks * 2u);
  const size_t gx_span_b = round128((size_t)C.n_xchunks);
  const size_t gx_lut_b = round128((size_t)C.n_xchunks * 128u);
  if (rem < 4u * gx_b + gx_meta_b + gx_span_b + gx_lut_b) return false;
  C.gx_off0 = (uint16_t*)p; p += gx_b;
  C.gx_off1 = (uint16_t*)p; p += gx_b;
  C.gx_w0 = (uint16_t*)p; p += gx_b;
  C.gx_w1 = (uint16_t*)p; p += gx_b;
  C.gx_base = (uint16_t*)p; p += gx_meta_b;
  C.gx_span = p; p += gx_span_b;
  C.gx_lut_idx = p; p += gx_lut_b;
  rem -= 4u * gx_b + gx_meta_b + gx_span_b + gx_lut_b;

  const float ow_over_w = (float)ow / (float)img_w;
  for (int x = 0; x < C.w_p64; x++) {
    if (x < img_w) {
      float gx = ((float)x + 0.5f) * ow_over_w - 0.5f;
      if (gx < 0.0f) gx = 0.0f;
      if (gx > (float)(ow - 1)) gx = (float)(ow - 1);
      const int i0 = clamp_i(floor_i(gx), 0, ow - 1);
      const int i1 = i0 + 1 < ow ? i0 + 1 : ow - 1;
      int w1 = clamp_i((int)((gx - (float)i0) * 16384.0f + 0.5f), 0, 16384);
      C.gx_off0[x] = (uint16_t)(i0 * 2);
      C.gx_off1[x] = (uint16_t)(i1 * 2);
      C.gx_w1[x] = (uint16_t)w1;
      C.gx_w0[x] = (uint16_t)(16384 - w1);
    } else {
      const int last = ow - 1;
      C.gx_off0[x] = (uint16_t)(last * 2); C.gx_off1[x] = (uint16_t)(last * 2);
      C.gx_w0[x] = 16384; C.gx_w1[x] = 0;
    }
  }
  for (int c = 0; c < C.n_xchunks; c++) {
    const int x0 = c << 6;
    int mn = ow - 1, mx = 0;
    for (int k = 0; k < 64; k++) {
      const int i0 = C.gx_off0[x0 + k] >> 1;
      const int i1 = C.gx_off1[x0 + k] >> 1;
      if (i0 < mn) mn = i0;
      if (i1 < mn) mn = i1;
      if (i0 > mx) mx = i0;
      if (i1 > mx) mx = i1;
    }
    const int span = mx - mn + 1;
    C.gx_base[c] = (uint16_t)mn;
    C.gx_span[c] = (uint8_t)(span <= 64 ? span : 255);
    uint8_t* dst = C.gx_lut_idx + (size_t)c * 128u;
    if (span <= 64) {
      for (int k = 0; k < 64; k++) {
        dst[2 * k + 0] = (uint8_t)((C.gx_off0[x0 + k] >> 1) - mn);
        dst[2 * k + 1] = (uint8_t)((C.gx_off1[x0 + k] >> 1) - mn);
      }
    } else {
      memset(dst, 0, 128u);
    }
  }

  // 2. Per-worker VTCM scratch (+128 B tail pad on vg/vd planes so unaligned HVX loads stay in-bounds)
  const size_t vg_plane_b = round128((size_t)C.ow_p64 * 2u + 128u);
  size_t wo = 0;
  C.vg_off = wo; wo += 4u * vg_plane_b;
  C.vd_off = wo; wo += 4u * vg_plane_b;
  C.gd_off = wo; wo += 24u * 128u;
  C.gdh_off = wo; wo += 16u * 128u;
  C.work_stride = round128(wo);
  const size_t work_total = (size_t)threads * C.work_stride;
  if (rem < work_total + 1024u) return false;
  C.work_base = p;
  p += work_total;
  rem -= work_total;

  // 3. Dynamically select largest power-of-2 rolling ring sizes (R, R_db) that fit remaining VTCM
  //    (+128 B tail pad on db_rsw so 64-byte unaligned loads for vlut32 stay in-bounds)
  C.img_rsw = (int)round128((size_t)(img_w + 2) * 4u);
  C.db_rsw = (int)round128((size_t)(ow + 2) * 4u + 128u);

  int best_R = 0, best_Rdb = 0;
  const int R_cand[] = {128, 64, 32, 16, 8};
  const int Rdb_cand[] = {64, 32, 16, 8};
  for (int i = 0; i < 5 && !best_R; i++) {
    const int Rc = R_cand[i];
    const int want_db = (Rc * oh + img_h - 1) / img_h + 4;
    for (int j = 3; j >= 0; j--) {
      const int Rdbc = Rdb_cand[j];
      if (Rdbc < want_db && j > 0) continue;
      const size_t img_bytes = round128((size_t)(Rc + 1) * (size_t)C.img_rsw);
      const size_t db_bytes = round128((size_t)(Rdbc + 1) * (size_t)C.db_rsw);
      const size_t need = 2u * img_bytes + 4u * db_bytes;
      if (need <= rem) { best_R = Rc; best_Rdb = Rdbc; break; }
    }
    if (!best_R) {
      // Try smallest R_db = 8 with this Rc
      const int Rdbc = 8;
      const size_t img_bytes = round128((size_t)(Rc + 1) * (size_t)C.img_rsw);
      const size_t db_bytes = round128((size_t)(Rdbc + 1) * (size_t)C.db_rsw);
      if (2u * img_bytes + 4u * db_bytes <= rem) { best_R = Rc; best_Rdb = Rdbc; }
    }
  }
  if (!best_R) return false;

  C.R = best_R;
  C.R_db = best_Rdb;
  const size_t img_bytes = round128((size_t)(C.R + 1) * (size_t)C.img_rsw);
  const size_t db_bytes = round128((size_t)(C.R_db + 1) * (size_t)C.db_rsw);
  C.prev_ring = p; p += img_bytes;
  C.cur_ring = p; p += img_bytes;
  for (int k = 0; k < 4; k++) { C.db_ring[k] = p; p += db_bytes; }
  C.img_region = (uint32_t)((size_t)(C.R + 1) * (size_t)C.img_rsw - 1u);
  C.db_region = (uint32_t)((size_t)(C.R_db + 1) * (size_t)C.db_rsw - 1u);

  // Choose core_h and halo: core_h = R/4 (at least enough so n_strips <= GEN_MAX_STRIPS)
  int core_h = C.R / 4;
  if (core_h < 4) core_h = 4;
  if (core_h > 48) core_h = 48;
  const int min_core = (img_h + GEN_MAX_STRIPS - 1) / GEN_MAX_STRIPS;
  if (core_h < min_core) core_h = min_core;
  if (core_h > C.R) core_h = C.R;
  C.core_h = core_h;
  C.halo = (C.R - core_h) / 2;
  C.n_strips = (img_h + core_h - 1) / core_h;

  // Build strip & phase schedule
  int loaded_img = 0;
  int loaded_db = 0;
  const float oh_over_h = (float)oh / (float)img_h;
  for (int s = 0; s < C.n_strips; s++) {
    GenStrip& st = C.strips[s];
    st.sy0 = s * core_h;
    st.sy1 = st.sy0 + core_h < img_h ? st.sy0 + core_h : img_h;
    st.win_y0 = st.sy0 - C.halo > 0 ? st.sy0 - C.halo : 0;
    st.win_y1 = st.sy1 + C.halo < img_h ? st.sy1 + C.halo : img_h;
    if (st.win_y1 - st.win_y0 > C.R) st.win_y0 = st.win_y1 - C.R;
    st.load_y0 = loaded_img;
    st.load_y1 = st.win_y1;
    if (st.load_y1 > loaded_img) loaded_img = st.load_y1;

    int ly0 = floor_i(((float)st.win_y0 + 0.5f) * oh_over_h - 0.5f) - 1;
    int ly1 = floor_i(((float)(st.win_y1 - 1) + 0.5f) * oh_over_h - 0.5f) + 2;
    if (ly0 < 0) ly0 = 0;
    if (ly1 > oh) ly1 = oh;
    if (ly1 - ly0 > C.R_db) {
      const int mid = (ly0 + ly1) >> 1;
      ly0 = clamp_i(mid - (C.R_db >> 1), 0, oh - C.R_db > 0 ? oh - C.R_db : 0);
      ly1 = ly0 + C.R_db < oh ? ly0 + C.R_db : oh;
    }
    if (ly1 < loaded_db) ly1 = loaded_db;
    if (ly1 - ly0 > C.R_db) ly0 = ly1 - C.R_db;
    st.db_y0 = ly0;
    st.db_y1 = ly1;
    st.db_load0 = loaded_db;
    st.db_load1 = ly1;
    if (st.db_load1 > loaded_db) loaded_db = st.db_load1;

    // Load phase subtasks:
    //   0 .. n_img_tasks - 1: prev + cur rows in chunks of 4 rows
    //   n_img_tasks .. n_img_tasks + n_db_tasks - 1: outdb rows (1 task per row)
    //   Strip 0 adds 1 subtask at the start to zero the black border rows R and R_db.
    const int n_img_rows = st.load_y1 - st.load_y0;
    const int n_img_tasks = (n_img_rows + 3) >> 2;
    const int n_db_tasks = st.db_load1 - st.db_load0;
    C.phases[2 * s].next = 0;
    C.phases[2 * s].done = 0;
    C.phases[2 * s].total = (s == 0 ? 1 : 0) + n_img_tasks + n_db_tasks;

    // Compute phase subtasks: 1 task per output row in [sy0, sy1)
    C.phases[2 * s + 1].next = 0;
    C.phases[2 * s + 1].done = 0;
    C.phases[2 * s + 1].total = st.sy1 - st.sy0;
  }
  C.n_phases = C.n_strips * 2;
  C.cur_phase = 0;
  return true;
}

static inline void copy_rgba_row_to_vtcm(uint8_t* dst_row, const uint8_t* src_row, int img_w) {
  ((uint32_t*)dst_row)[0] = 0u;
  uint8_t* d = dst_row + 4;
  int x = 0;
#ifdef __hexagon__
  for (; x + 32 <= img_w; x += 32)
    *(HVX_UVector*)(d + (size_t)x * 4u) = *(const HVX_UVector*)(src_row + (size_t)x * 4u);
#endif
  if (x < img_w) memcpy(d + (size_t)x * 4u, src_row + (size_t)x * 4u, (size_t)(img_w - x) * 4u);
  ((uint32_t*)dst_row)[img_w + 1] = 0u;
}

static inline void copy_outdb_row_to_vtcm(uint32_t* dst_row, const uint16_t* src_row, int ow) {
  // Word c (0..ow): low 16 = L(c-1), high 16 = L(c), with L(-1) = L(ow) = 0; word ow+1 = 0
  dst_row[0] = (uint32_t)(uint16_t)(src_row[0] ^ 0x8000u) << 16;
  int x = 0;
#ifdef __hexagon__
  const HVX_Vector flip = Q6_Vh_vsplat_R((int16_t)0x8000);
  for (; x + 64 <= ow - 1; x += 64) {
    const HVX_Vector a = Q6_V_vxor_VV(*(const HVX_UVector*)(src_row + x), flip);
    const HVX_Vector b = Q6_V_vxor_VV(*(const HVX_UVector*)(src_row + x + 1), flip);
    const HVX_VectorPair pr = Q6_W_vshuff_VVR(b, a, -2);
    *(HVX_UVector*)(dst_row + x + 1) = Q6_V_lo_W(pr);
    *(HVX_UVector*)(dst_row + x + 33) = Q6_V_hi_W(pr);
  }
#endif
  for (; x < ow - 1; x++) {
    const uint16_t a = (uint16_t)(src_row[x] ^ 0x8000u);
    const uint16_t b = (uint16_t)(src_row[x + 1] ^ 0x8000u);
    dst_row[x + 1] = (uint32_t)a | ((uint32_t)b << 16);
  }
  dst_row[ow] = (uint32_t)(uint16_t)(src_row[ow - 1] ^ 0x8000u);
  dst_row[ow + 1] = 0u;
}

// Vertically interpolate 4 planar U16 channels at rows (gy0, gy1) with weights (wy0, wy1) into signed int16 VTCM planes.
static inline void vinterp_flow4(const uint8_t* planar, int ps16, int ow, int gy0, int gy1, int wy0, int wy1,
                                 uint8_t* dst_base, size_t plane_b) {
  const int row_b = 4 * ps16;
  for (int ch = 0; ch < 4; ch++) {
    const uint16_t* r0 = (const uint16_t*)(planar + (size_t)gy0 * (size_t)row_b + (size_t)ch * (size_t)ps16);
    const uint16_t* r1 = (const uint16_t*)(planar + (size_t)gy1 * (size_t)row_b + (size_t)ch * (size_t)ps16);
    int16_t* d = (int16_t*)(dst_base + (size_t)ch * plane_b);
    int x = 0;
#ifdef __hexagon__
    const HVX_Vector flip = Q6_Vh_vsplat_R((int16_t)0x8000);
    const HVX_Vector v_wy0 = Q6_Vh_vsplat_R((int16_t)wy0);
    const HVX_Vector v_wy1 = Q6_Vh_vsplat_R((int16_t)wy1);
    for (; x < ow; x += 64) {
      const HVX_Vector s0 = Q6_V_vxor_VV(*(const HVX_Vector*)(r0 + x), flip);
      const HVX_Vector s1 = Q6_V_vxor_VV(*(const HVX_Vector*)(r1 + x), flip);
      const HVX_VectorPair w = Q6_Ww_vmpyacc_WwVhVh(Q6_Ww_vmpy_VhVh(s0, v_wy0), s1, v_wy1);
      *(HVX_Vector*)(d + x) = Q6_Vh_vasr_VwVwR_rnd_sat(Q6_V_hi_W(w), Q6_V_lo_W(w), 14);
    }
#else
    for (; x < ow; x++) {
      const int32_t s0 = (int32_t)(int16_t)(r0[x] ^ 0x8000u);
      const int32_t s1 = (int32_t)(int16_t)(r1[x] ^ 0x8000u);
      const int32_t v = (s0 * wy0 + s1 * wy1 + 8192) >> 14;
      d[x] = (int16_t)clamp_i(v, -32768, 32767);
    }
#endif
  }
}

// Exact bit-identical scalar pixel synthesis from DDR (used both as out-of-window fallback on DSP and reference check).
static inline void sample_rgba_q6_ddr(const uint8_t* img, int stride, int w, int h,
                                      int32_t sx_q8, int32_t sy_q8, int16_t out_q6[4]) {
  const int ix0 = sx_q8 >> 8, fx = sx_q8 & 255;
  const int iy0 = sy_q8 >> 8, fy = sy_q8 & 255;
  const int ix1 = ix0 + 1, iy1 = iy0 + 1;
  auto px = [&](int ix, int iy, int ch) -> int32_t {
    if ((unsigned)ix >= (unsigned)w || (unsigned)iy >= (unsigned)h) return 0;
    return img[(size_t)iy * (size_t)stride + (size_t)ix * 4u + (size_t)ch];
  };
  const int32_t ifx = 256 - fx;
  const int32_t fy_q15 = fy << 7;
  for (int ch = 0; ch < 4; ch++) {
    const int32_t p00 = px(ix0, iy0, ch), p10 = px(ix1, iy0, ch);
    const int32_t p01 = px(ix0, iy1, ch), p11 = px(ix1, iy1, ch);
    const int32_t top = (p00 * ifx + p10 * fx + 2) >> 2;  // Q6 (0..16320)
    const int32_t bot = (p01 * ifx + p11 * fx + 2) >> 2;
    const int32_t diff = bot - top;
    const int32_t delta = (diff * fy_q15 + 16384) >> 15;
    out_q6[ch] = (int16_t)(top + delta);
  }
}

static inline int32_t sample_logit_q10_ddr(const uint8_t* outdb, int ps16, int ow, int oh, int ch,
                                           int32_t lx_q12, int32_t ly_q12) {
  const int ix0 = lx_q12 >> 12, fx = lx_q12 & 4095;
  const int iy0 = ly_q12 >> 12, fy = ly_q12 & 4095;
  const int ix1 = ix0 + 1, iy1 = iy0 + 1;
  const int row_b = 4 * ps16;
  auto rd = [&](int ix, int iy) -> int32_t {
    if ((unsigned)ix >= (unsigned)ow || (unsigned)iy >= (unsigned)oh) return 0;
    const uint16_t* r = (const uint16_t*)(outdb + (size_t)iy * (size_t)row_b + (size_t)ch * (size_t)ps16);
    return (int32_t)(int16_t)(r[ix] ^ 0x8000u);
  };
  const int32_t t00 = rd(ix0, iy0), t10 = rd(ix1, iy0);
  const int32_t t01 = rd(ix0, iy1), t11 = rd(ix1, iy1);
  const int32_t v0 = ((t00 << 12) + (t10 - t00) * fx + 2048) >> 12;
  const int32_t v1 = ((t01 << 12) + (t11 - t01) * fx + 2048) >> 12;
  return ((v0 << 12) + (v1 - v0) * fy + 2048) >> 12;
}

static inline void gen_pixel_ddr_from_gd(const GenCtx& C, int x, int y,
                                         const int32_t g[4], const int32_t d[4], uint8_t out_px[4]) {
  const int32_t half_a = 1 << (C.sh_a - 1);
  const int32_t half_b = 1 << (C.sh_b - 1);
  const int32_t sx[4] = {
    (x << 8) + ((g[0] * C.scale_a_q + half_a) >> C.sh_a),
    (x << 8) + ((g[2] * C.scale_b_q + half_b) >> C.sh_b),
    (x << 8) + ((d[0] * C.scale_a_q + half_a) >> C.sh_a),
    (x << 8) + ((d[2] * C.scale_b_q + half_b) >> C.sh_b),
  };
  const int32_t sy[4] = {
    (y << 8) + ((g[1] * C.scale_a_q + half_a) >> C.sh_a),
    (y << 8) + ((g[3] * C.scale_b_q + half_b) >> C.sh_b),
    (y << 8) + ((d[1] * C.scale_a_q + half_a) >> C.sh_a),
    (y << 8) + ((d[3] * C.scale_b_q + half_b) >> C.sh_b),
  };

  int16_t col[4][4];
  sample_rgba_q6_ddr(C.prev, C.prev_stride, C.img_w, C.img_h, sx[0], sy[0], col[0]);
  sample_rgba_q6_ddr(C.cur,  C.cur_stride,  C.img_w, C.img_h, sx[1], sy[1], col[1]);
  sample_rgba_q6_ddr(C.prev, C.prev_stride, C.img_w, C.img_h, sx[2], sy[2], col[2]);
  sample_rgba_q6_ddr(C.cur,  C.cur_stride,  C.img_w, C.img_h, sx[3], sy[3], col[3]);

  int32_t l[4];
  for (int k = 0; k < 4; k++) {
    const int32_t lx_q12 = (int32_t)(((int64_t)((sx[k] + 128) << 8) * (int64_t)C.rx_q28) >> 32) - 2048;
    const int32_t ly_q12 = (int32_t)(((int64_t)((sy[k] + 128) << 8) * (int64_t)C.ry_q28) >> 32) - 2048;
    l[k] = sample_logit_q10_ddr(C.outdb, C.ps16, C.ow, C.oh, k, lx_q12, ly_q12);
  }
  int32_t m = l[0];
  if (l[1] > m) m = l[1];
  if (l[2] > m) m = l[2];
  if (l[3] > m) m = l[3];

  int32_t wt[4];
  for (int k = 0; k < 4; k++) {
    const int32_t wk = exp_neg_q15_scalar(l[k] - m);
    const int32_t tk = (k & 1) ? C.t2_q15 : C.t1_q15;
    wt[k] = (wk * tk + 16384) >> 15;
  }
  int32_t a[4];
  norm_weights_q13_scalar(wt, a);
  for (int ch = 0; ch < 4; ch++) {
    int32_t acc = 0;
    for (int k = 0; k < 4; k++) {
      acc += ((int32_t)col[k][ch] * (a[k] << 1) + 16384) >> 15;
    }
    const int32_t v = (acc + 16) >> 5;
    out_px[ch] = (uint8_t)clamp_i(v, 0, 255);
  }
}

#ifdef __hexagon__
// Bilinear RGBA8 interpolation of 32 pixels from 4 gathered RGBA8 vectors into (RB, GA) Q6 halfword vectors.
static inline void bilinear_rgba_q6_hvx(HVX_Vector p00, HVX_Vector p10, HVX_Vector p01, HVX_Vector p11,
                                        HVX_Vector fx_w, HVX_Vector fy_w,
                                        HVX_Vector& out_rb, HVX_Vector& out_ga) {
  // Broadcast fx (0..255 per word) to all 4 bytes of each pixel word
  HVX_Vector fx4 = Q6_V_vor_VV(fx_w, Q6_Vw_vasl_VwR(fx_w, 8));
  fx4 = Q6_V_vor_VV(fx4, Q6_Vw_vasl_VwR(fx4, 16));
  const HVX_Vector ifx4 = Q6_V_vnot_V(fx4);
  const HVX_Vector ones_b = Q6_Vb_vsplat_R(1);
  // Horizontal lerp: p00*(255 - fx) + p10*fx + p00 = p00*(256 - fx) + p10*fx in exact U16 Q8 (0..65280)
  // Wuh_vmpy puts even bytes (R, B) in lo and odd bytes (G, A) in hi.
  HVX_VectorPair w0 = Q6_Wuh_vmpy_VubVub(p00, ifx4);
  w0 = Q6_Wuh_vmpyacc_WuhVubVub(w0, p10, fx4);
  w0 = Q6_Wuh_vmpyacc_WuhVubVub(w0, p00, ones_b);
  HVX_VectorPair w1 = Q6_Wuh_vmpy_VubVub(p01, ifx4);
  w1 = Q6_Wuh_vmpyacc_WuhVubVub(w1, p11, fx4);
  w1 = Q6_Wuh_vmpyacc_WuhVubVub(w1, p01, ones_b);

  // Convert Q8 (0..65280) -> Q6 (0..16320, fits signed int16) with rounding (+2 >> 2)
  const HVX_Vector c2 = Q6_Vh_vsplat_R(2);
  const HVX_Vector top_rb = Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(Q6_V_lo_W(w0), c2), 2);
  const HVX_Vector bot_rb = Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(Q6_V_lo_W(w1), c2), 2);
  const HVX_Vector top_ga = Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(Q6_V_hi_W(w0), c2), 2);
  const HVX_Vector bot_ga = Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(Q6_V_hi_W(w1), c2), 2);

  // Broadcast fy << 7 (Q15 in 0..32640) to both halfwords of each pixel word -> matches [R,B] and [G,A]
  const HVX_Vector fy_q15 = Q6_Vw_vasl_VwR(fy_w, 7);
  const HVX_Vector fy_dup = Q6_V_vor_VV(fy_q15, Q6_Vw_vasl_VwR(fy_q15, 16));

  out_rb = Q6_Vh_vadd_VhVh(top_rb, Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vh_vsub_VhVh(bot_rb, top_rb), fy_dup));
  out_ga = Q6_Vh_vadd_VhVh(top_ga, Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vh_vsub_VhVh(bot_ga, top_ga), fy_dup));
}

// Bilinear logit interpolation of 32 pixels from top & bottom pair-packed (L0, L1) gathered words -> signed Q10 Vw.
static inline HVX_Vector bilinear_logit_q10_hvx(HVX_Vector w0, HVX_Vector w1, HVX_Vector fx_w, HVX_Vector fy_w) {
  const HVX_Vector c2048 = Q6_V_vsplat_R(2048);
  const HVX_Vector t00 = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(w0, 16), 16);
  const HVX_Vector t10 = Q6_Vw_vasr_VwR(w0, 16);
  const HVX_Vector t01 = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(w1, 16), 16);
  const HVX_Vector t11 = Q6_Vw_vasr_VwR(w1, 16);
  const HVX_Vector v0 = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(t00, 12),
                         Q6_Vw_vmpyie_VwVuh(Q6_Vw_vsub_VwVw(t10, t00), fx_w)), c2048), 12);
  const HVX_Vector v1 = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(t01, 12),
                         Q6_Vw_vmpyie_VwVuh(Q6_Vw_vsub_VwVw(t11, t01), fx_w)), c2048), 12);
  return Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(v0, 12),
          Q6_Vw_vmpyie_VwVuh(Q6_Vw_vsub_VwVw(v1, v0), fy_w)), c2048), 12);
}

static inline int hvx_or_reduce_nonzero(HVX_Vector v) {
  v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
  v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
  v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
  v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 8));
  v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 4));
  return Q6_R_vextract_VR(v, 0);
}

// Zero per-hypothesis vextract stalls: batch all 24 vgather_ARMVw, then consume.
// gd_in[0..3] = g[0..3] (Vw), gd_in[4..7] = d[0..3] (Vw) in VTCM gdh[].
static inline void gen_chunk32_hvx(const GenCtx& C, const GenStrip& st, int x0, int n_pix, int y,
                                   HVX_Vector base_x,
                                   const HVX_Vector* gd_in, HVX_Vector* gd, uint8_t* out_row) {
  const HVX_Vector zero = Q6_V_vzero();
  const HVX_Vector one = Q6_V_vsplat_R(1);
  const HVX_Vector mask255 = Q6_V_vsplat_R(255);
  const HVX_Vector c128 = Q6_V_vsplat_R(128);
  const HVX_Vector base_y = Q6_V_vsplat_R(y << 8);

  const HVX_Vector v_sa = Q6_V_vsplat_R(C.scale_a_q);
  const HVX_Vector v_sb = Q6_V_vsplat_R(C.scale_b_q);
  const HVX_Vector v_ha = Q6_V_vsplat_R(1 << (C.sh_a - 1));
  const HVX_Vector v_hb = Q6_V_vsplat_R(1 << (C.sh_b - 1));

  const HVX_Vector v_img_w1 = Q6_V_vsplat_R(C.img_w + 1);
  const HVX_Vector v_img_h = Q6_V_vsplat_R(C.img_h);
  const HVX_Vector v_wy0 = Q6_V_vsplat_R(st.win_y0);
  const HVX_Vector v_wy1 = Q6_V_vsplat_R(st.win_y1);
  const HVX_Vector v_R = Q6_V_vsplat_R(C.R);
  const HVX_Vector v_Rmask = Q6_V_vsplat_R(C.R - 1);
  const HVX_Vector v_irsw = Q6_V_vsplat_R(C.img_rsw);

  const HVX_Vector v_rx = Q6_V_vsplat_R(C.rx_q28);
  const HVX_Vector v_ry = Q6_V_vsplat_R(C.ry_q28);
  const HVX_Vector c2048 = Q6_V_vsplat_R(2048);
  const HVX_Vector mask4095 = Q6_V_vsplat_R(4095);
  const HVX_Vector v_ow = Q6_V_vsplat_R(C.ow);
  const HVX_Vector v_ow1 = Q6_V_vsplat_R(C.ow + 1);
  const HVX_Vector v_oh = Q6_V_vsplat_R(C.oh);
  const HVX_Vector v_dby0 = Q6_V_vsplat_R(st.db_y0);
  const HVX_Vector v_dby1 = Q6_V_vsplat_R(st.db_y1);
  const HVX_Vector v_Rdb = Q6_V_vsplat_R(C.R_db);
  const HVX_Vector v_Rdbmask = Q6_V_vsplat_R(C.R_db - 1);
  const HVX_Vector v_dbrsw = Q6_V_vsplat_R(C.db_rsw);

  const uint32_t img_base[4] = {
    (uint32_t)(uintptr_t)C.prev_ring, (uint32_t)(uintptr_t)C.cur_ring,
    (uint32_t)(uintptr_t)C.prev_ring, (uint32_t)(uintptr_t)C.cur_ring
  };

  HVX_Vector oob_v = zero;
  HVX_Vector fx_img[4], fy_img[4], fx_db[4], fy_db[4];

  auto map_row = [&](HVX_Vector iy, HVX_Vector vh, HVX_Vector vw0, HVX_Vector vw1,
                     HVX_Vector vR, HVX_Vector vMask) -> HVX_Vector {
    const HVX_VectorPred in_img = Q6_Q_and_QQ(Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(zero, iy)), Q6_Q_vcmp_gt_VwVw(vh, iy));
    const HVX_VectorPred in_win = Q6_Q_and_QQ(Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(vw0, iy)), Q6_Q_vcmp_gt_VwVw(vw1, iy));
    const HVX_VectorPred is_oob = Q6_Q_and_QQn(in_img, in_win);
    oob_v = Q6_V_vmux_QVV(is_oob, one, oob_v);
    return Q6_V_vmux_QVV(Q6_Q_and_QQ(in_img, in_win), Q6_V_vand_VV(iy, vMask), vR);
  };

  for (int k = 0; k < 4; k++) {
    const HVX_Vector v_sc = (k & 1) ? v_sb : v_sa;
    const HVX_Vector v_hf = (k & 1) ? v_hb : v_ha;
    const int sh = (k & 1) ? C.sh_b : C.sh_a;
    const HVX_Vector sx = Q6_Vw_vadd_VwVw(base_x, Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(gd_in[2 * k + 0], v_sc), v_hf), sh));
    const HVX_Vector sy = Q6_Vw_vadd_VwVw(base_y, Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(gd_in[2 * k + 1], v_sc), v_hf), sh));

    const HVX_Vector ix0 = Q6_Vw_vasr_VwR(sx, 8);
    const HVX_Vector iy0 = Q6_Vw_vasr_VwR(sy, 8);
    fx_img[k] = Q6_V_vand_VV(sx, mask255);
    fy_img[k] = Q6_V_vand_VV(sy, mask255);

    const HVX_Vector cx0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vadd_VwVw(ix0, one), zero), v_img_w1);
    const HVX_Vector cx1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vadd_VwVw(ix0, Q6_V_vsplat_R(2)), zero), v_img_w1);
    const HVX_Vector r0 = map_row(iy0, v_img_h, v_wy0, v_wy1, v_R, v_Rmask);
    const HVX_Vector r1 = map_row(Q6_Vw_vadd_VwVw(iy0, one), v_img_h, v_wy0, v_wy1, v_R, v_Rmask);
    const HVX_Vector ro0 = Q6_Vw_vmpyie_VwVuh(r0, v_irsw);
    const HVX_Vector ro1 = Q6_Vw_vmpyie_VwVuh(r1, v_irsw);
    const HVX_Vector xo0 = Q6_Vw_vasl_VwR(cx0, 2);
    const HVX_Vector xo1 = Q6_Vw_vasl_VwR(cx1, 2);
    Q6_vgather_ARMVw(gd + 4 * k + 0, img_base[k], C.img_region, Q6_Vw_vadd_VwVw(ro0, xo0));
    Q6_vgather_ARMVw(gd + 4 * k + 1, img_base[k], C.img_region, Q6_Vw_vadd_VwVw(ro0, xo1));
    Q6_vgather_ARMVw(gd + 4 * k + 2, img_base[k], C.img_region, Q6_Vw_vadd_VwVw(ro1, xo0));
    Q6_vgather_ARMVw(gd + 4 * k + 3, img_base[k], C.img_region, Q6_Vw_vadd_VwVw(ro1, xo1));

    const HVX_Vector lx = Q6_Vw_vsub_VwVw(mul_hi_w(Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(sx, c128), 8), v_rx), c2048);
    const HVX_Vector ly = Q6_Vw_vsub_VwVw(mul_hi_w(Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(sy, c128), 8), v_ry), c2048);
    const HVX_Vector lix0 = Q6_Vw_vasr_VwR(lx, 12);
    const HVX_Vector liy0 = Q6_Vw_vasr_VwR(ly, 12);
    fx_db[k] = Q6_V_vand_VV(lx, mask4095);
    fy_db[k] = Q6_V_vand_VV(ly, mask4095);

    const HVX_VectorPred lx_ok = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(lix0, Q6_V_vsplat_R(-2)), Q6_Q_vcmp_gt_VwVw(v_ow, lix0));
    const HVX_Vector lc = Q6_V_vmux_QVV(lx_ok, Q6_Vw_vadd_VwVw(lix0, one), v_ow1);
    const HVX_Vector lr0 = map_row(liy0, v_oh, v_dby0, v_dby1, v_Rdb, v_Rdbmask);
    const HVX_Vector lr1 = map_row(Q6_Vw_vadd_VwVw(liy0, one), v_oh, v_dby0, v_dby1, v_Rdb, v_Rdbmask);
    const HVX_Vector lxo = Q6_Vw_vasl_VwR(lc, 2);
    const uint32_t dbb = (uint32_t)(uintptr_t)C.db_ring[k];
    Q6_vgather_ARMVw(gd + 16 + 2 * k + 0, dbb, C.db_region, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(lr0, v_dbrsw), lxo));
    Q6_vgather_ARMVw(gd + 16 + 2 * k + 1, dbb, C.db_region, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(lr1, v_dbrsw), lxo));
  }

  // Consume gathered RGBA8 pixels (bilinear -> Q6 RB / GA)
  HVX_Vector c_rb[4], c_ga[4];
  for (int k = 0; k < 4; k++) {
    bilinear_rgba_q6_hvx(gd[4 * k + 0], gd[4 * k + 1], gd[4 * k + 2], gd[4 * k + 3],
                         fx_img[k], fy_img[k], c_rb[k], c_ga[k]);
  }

  // Consume gathered logits (bilinear -> Q10 signed Vw)
  HVX_Vector l[4];
  for (int k = 0; k < 4; k++) {
    l[k] = bilinear_logit_q10_hvx(gd[16 + 2 * k + 0], gd[16 + 2 * k + 1], fx_db[k], fy_db[k]);
  }

  // Overflow-safe softmax + timestamp weights
  const HVX_Vector m = Q6_Vw_vmax_VwVw(Q6_Vw_vmax_VwVw(l[0], l[1]), Q6_Vw_vmax_VwVw(l[2], l[3]));
  const HVX_Vector v_t1 = Q6_V_vsplat_R(C.t1_q15);
  const HVX_Vector v_t2 = Q6_V_vsplat_R(C.t2_q15);
  const HVX_Vector c16384 = Q6_V_vsplat_R(16384);
  HVX_Vector wt[4];
  for (int k = 0; k < 4; k++) {
    const HVX_Vector wk = exp_neg_q15_hvx(Q6_Vw_vsub_VwVw(l[k], m));
    wt[k] = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(wk, (k & 1) ? v_t2 : v_t1), c16384), 15);
  }

  // Vectorized Newton-Raphson Q13 normalization (2 iterations => >14.5 bits exact for Q13)
  const HVX_Vector denom = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(wt[0], wt[1]), Q6_Vw_vadd_VwVw(wt[2], wt[3]));
  const HVX_VectorPred is_z = Q6_Q_vcmp_eq_VwVw(denom, zero);
  const HVX_Vector d_safe = Q6_V_vmux_QVV(is_z, one, denom);
  const HVX_Vector lz = Q6_Vuw_vcl0_Vuw(d_safe);
  const HVX_Vector s = Q6_Vw_vsub_VwVw(lz, one);
  const HVX_Vector x_q31 = Q6_Vw_vasl_VwVw(d_safe, s);
  HVX_Vector y_nr = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R((int32_t)0x5D413CCDu), Q6_Vw_vasr_VwR(x_q31, 1));
  const HVX_Vector c_two28 = Q6_V_vsplat_R(0x20000000);
#pragma clang loop unroll(full)
  for (int it = 0; it < 2; it++) {
    const HVX_Vector xy = mul_hi_w(x_q31, y_nr);
    const HVX_Vector err = Q6_Vw_vsub_VwVw(c_two28, xy);
    y_nr = Q6_Vw_vasl_VwR(mul_hi_w(y_nr, err), 4);
  }
  const HVX_Vector shift = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(30), s);
  const HVX_Vector half_sh = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwVw(one, shift), 1);
  const HVX_Vector c8192 = Q6_V_vsplat_R(8192);

  HVX_Vector acc_rb = zero, acc_ga = zero;
  for (int k = 0; k < 4; k++) {
    const HVX_Vector pk = mul_hi_w(Q6_Vw_vasl_VwR(wt[k], 15), y_nr);
    HVX_Vector ak = Q6_Vw_vasr_VwVw(Q6_Vw_vadd_VwVw(pk, half_sh), shift);
    ak = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(ak, zero), c8192);
    ak = Q6_V_vmux_QVV(is_z, zero, ak);
    const HVX_Vector a14 = Q6_Vw_vasl_VwR(ak, 1);
    const HVX_Vector a_dup = Q6_V_vor_VV(a14, Q6_Vw_vasl_VwR(a14, 16));
    acc_rb = Q6_Vh_vadd_VhVh(acc_rb, Q6_Vh_vmpy_VhVh_s1_rnd_sat(c_rb[k], a_dup));
    acc_ga = Q6_Vh_vadd_VhVh(acc_ga, Q6_Vh_vmpy_VhVh_s1_rnd_sat(c_ga[k], a_dup));
  }

  // Pack Q5 (RB, GA) -> linear RGBA8 and store (never past img_w * 4)
  const HVX_Vector out_rgba = Q6_Vub_vasr_VhVhR_rnd_sat(acc_ga, acc_rb, 5);
  if (n_pix == 32) {
    *(HVX_UVector*)(out_row + (size_t)x0 * 4u) = out_rgba;
  } else {
    alignas(128) uint8_t tmp[128];
    *(HVX_Vector*)tmp = out_rgba;
    memcpy(out_row + (size_t)x0 * 4u, tmp, (size_t)n_pix * 4u);
  }

  // Check if any valid lane needed DDR fallback (single vextract per 32 pixels)
  if (n_pix < 32) oob_v = Q6_V_vmux_QVV(Q6_Q_vsetq_R(n_pix * 4), oob_v, zero);
  if (hvx_or_reduce_nonzero(oob_v) != 0) {
    alignas(128) int32_t oob_arr[32], g_arr[4][32], d_arr[4][32];
    *(HVX_Vector*)oob_arr = oob_v;
    for (int ch = 0; ch < 4; ch++) {
      *(HVX_Vector*)g_arr[ch] = gd_in[ch];
      *(HVX_Vector*)d_arr[ch] = gd_in[4 + ch];
    }
    for (int lane = 0; lane < n_pix; lane++) {
      if (!oob_arr[lane]) continue;
      const int32_t gv[4] = {g_arr[0][lane], g_arr[1][lane], g_arr[2][lane], g_arr[3][lane]};
      const int32_t dv[4] = {d_arr[0][lane], d_arr[1][lane], d_arr[2][lane], d_arr[3][lane]};
      gen_pixel_ddr_from_gd(C, x0 + lane, y, gv, dv, out_row + (size_t)(x0 + lane) * 4u);
    }
  }
}

static inline HVX_VectorPair vlut16_pair_hvx(const int16_t* src_base, HVX_Vector idx_pair, int span) {
  const HVX_Vector s = *(const HVX_UVector*)src_base;
  const HVX_VectorPair sh = Q6_W_vshuff_VVR(s, s, -2);
  const HVX_Vector t01 = Q6_V_lo_W(sh);
  HVX_VectorPair vp = Q6_Wh_vlut16_VbVhI(idx_pair, t01, 0);
  if (span > 16) vp = Q6_Wh_vlut16or_WhVbVhI(vp, idx_pair, t01, 1);
  if (span > 32) {
    const HVX_Vector t23 = Q6_V_hi_W(sh);
    vp = Q6_Wh_vlut16or_WhVbVhI(vp, idx_pair, t23, 2);
    if (span > 48) vp = Q6_Wh_vlut16or_WhVbVhI(vp, idx_pair, t23, 3);
  }
  return vp;
}
#endif

// Compute one output row y inside strip `st` on worker `worker`.
static inline void gen_compute_row(const GenCtx& C, const GenStrip& st, int y, int worker) {
  uint8_t* const wbuf = C.work_base + (size_t)worker * C.work_stride;
  uint8_t* const vg_base = wbuf + C.vg_off;
  uint8_t* const vd_base = wbuf + C.vd_off;
  const size_t vg_plane_b = round128((size_t)C.ow_p64 * 2u + 128u);
  uint8_t* const out_row = C.out + (size_t)y * (size_t)C.out_stride;

  // Vertical taps for g/d at row y (CLAMP_TO_EDGE)
  float gy = ((float)y + 0.5f) * ((float)C.oh / (float)C.img_h) - 0.5f;
  if (gy < 0.0f) gy = 0.0f;
  if (gy > (float)(C.oh - 1)) gy = (float)(C.oh - 1);
  const int gy0 = clamp_i(floor_i(gy), 0, C.oh - 1);
  const int gy1 = gy0 + 1 < C.oh ? gy0 + 1 : C.oh - 1;
  const int wy1 = clamp_i((int)((gy - (float)gy0) * 16384.0f + 0.5f), 0, 16384);
  const int wy0 = 16384 - wy1;

  vinterp_flow4(C.outg, C.ps16, C.ow, gy0, gy1, wy0, wy1, vg_base, vg_plane_b);
  vinterp_flow4(C.outda, C.ps16, C.ow, gy0, gy1, wy0, wy1, vd_base, vg_plane_b);

#ifdef __hexagon__
  HVX_Vector* const gd = (HVX_Vector*)(wbuf + C.gd_off);
  HVX_Vector* const gdh = (HVX_Vector*)(wbuf + C.gdh_off);
  const uint32_t vreg = (uint32_t)((size_t)C.ow_p64 * 2u - 1u);
  alignas(128) static const int32_t kRamp0[32] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
  };
  const HVX_Vector ramp0_31 = *(const HVX_Vector*)kRamp0;
  const HVX_Vector step32_q8 = Q6_V_vsplat_R(32 << 8);
  HVX_Vector base_x = Q6_Vw_vasl_VwR(ramp0_31, 8);

  for (int c = 0, x0 = 0; x0 < C.img_w; c++, x0 += 64) {
    const HVX_Vector wx0 = *(const HVX_Vector*)(C.gx_w0 + x0);
    const HVX_Vector wx1 = *(const HVX_Vector*)(C.gx_w1 + x0);
    const int span = C.gx_span[c];
    // Store unpacked lo32 in gdh[0..7] and hi32 in gdh[8..15] (VTCM, zero stack spills!)
    if (span <= 64) {
      const int bi = C.gx_base[c];
      const HVX_Vector idx_pair = *(const HVX_Vector*)(C.gx_lut_idx + (size_t)c * 128u);
      for (int ch = 0; ch < 4; ch++) {
        const int16_t* pg = (const int16_t*)(vg_base + (size_t)ch * vg_plane_b) + bi;
        const HVX_VectorPair vg = vlut16_pair_hvx(pg, idx_pair, span);
        const HVX_VectorPair wg = Q6_Ww_vmpyacc_WwVhVh(Q6_Ww_vmpy_VhVh(Q6_V_lo_W(vg), wx0), Q6_V_hi_W(vg), wx1);
        const HVX_VectorPair gp = Q6_Ww_vunpack_Vh(Q6_Vh_vasr_VwVwR_rnd_sat(Q6_V_hi_W(wg), Q6_V_lo_W(wg), 14));
        gdh[ch] = Q6_V_lo_W(gp);
        gdh[8 + ch] = Q6_V_hi_W(gp);

        const int16_t* pd = (const int16_t*)(vd_base + (size_t)ch * vg_plane_b) + bi;
        const HVX_VectorPair vd = vlut16_pair_hvx(pd, idx_pair, span);
        const HVX_VectorPair wd = Q6_Ww_vmpyacc_WwVhVh(Q6_Ww_vmpy_VhVh(Q6_V_lo_W(vd), wx0), Q6_V_hi_W(vd), wx1);
        const HVX_VectorPair dp = Q6_Ww_vunpack_Vh(Q6_Vh_vasr_VwVwR_rnd_sat(Q6_V_hi_W(wd), Q6_V_lo_W(wd), 14));
        gdh[4 + ch] = Q6_V_lo_W(dp);
        gdh[12 + ch] = Q6_V_hi_W(dp);
      }
    } else {
      const HVX_Vector off0 = *(const HVX_Vector*)(C.gx_off0 + x0);
      const HVX_Vector off1 = *(const HVX_Vector*)(C.gx_off1 + x0);
      for (int ch = 0; ch < 4; ch++) {
        const uint32_t bg = (uint32_t)(uintptr_t)(vg_base + (size_t)ch * vg_plane_b);
        const uint32_t bd = (uint32_t)(uintptr_t)(vd_base + (size_t)ch * vg_plane_b);
        Q6_vgather_ARMVh(gd + 0, bg, vreg, off0);
        Q6_vgather_ARMVh(gd + 1, bg, vreg, off1);
        Q6_vgather_ARMVh(gd + 2, bd, vreg, off0);
        Q6_vgather_ARMVh(gd + 3, bd, vreg, off1);
        const HVX_VectorPair wg = Q6_Ww_vmpyacc_WwVhVh(Q6_Ww_vmpy_VhVh(gd[0], wx0), gd[1], wx1);
        const HVX_VectorPair gp = Q6_Ww_vunpack_Vh(Q6_Vh_vasr_VwVwR_rnd_sat(Q6_V_hi_W(wg), Q6_V_lo_W(wg), 14));
        gdh[ch] = Q6_V_lo_W(gp);
        gdh[8 + ch] = Q6_V_hi_W(gp);
        const HVX_VectorPair wd = Q6_Ww_vmpyacc_WwVhVh(Q6_Ww_vmpy_VhVh(gd[2], wx0), gd[3], wx1);
        const HVX_VectorPair dp = Q6_Ww_vunpack_Vh(Q6_Vh_vasr_VwVwR_rnd_sat(Q6_V_hi_W(wd), Q6_V_lo_W(wd), 14));
        gdh[4 + ch] = Q6_V_lo_W(dp);
        gdh[12 + ch] = Q6_V_hi_W(dp);
      }
    }
    const int n0 = C.img_w - x0 < 32 ? C.img_w - x0 : 32;
    gen_chunk32_hvx(C, st, x0, n0, y, base_x, gdh, gd, out_row);
    base_x = Q6_Vw_vadd_VwVw(base_x, step32_q8);
    if (x0 + 32 < C.img_w) {
      const int n1 = C.img_w - (x0 + 32) < 32 ? C.img_w - (x0 + 32) : 32;
      gen_chunk32_hvx(C, st, x0 + 32, n1, y, base_x, gdh + 8, gd, out_row);
    }
    base_x = Q6_Vw_vadd_VwVw(base_x, step32_q8);
  }
#else
  // Host x86-64: exercises the exact rolling VTCM ring AND out-of-window DDR fallback with identical integer math!
  const int32_t half_a = 1 << (C.sh_a - 1);
  const int32_t half_b = 1 << (C.sh_b - 1);
  for (int x = 0; x < C.img_w; x++) {
    const int i0 = C.gx_off0[x] >> 1;
    const int i1 = C.gx_off1[x] >> 1;
    const int wx0 = C.gx_w0[x], wx1 = C.gx_w1[x];
    int32_t g[4], d[4];
    for (int ch = 0; ch < 4; ch++) {
      const int16_t* pg = (const int16_t*)(vg_base + (size_t)ch * vg_plane_b);
      const int16_t* pd = (const int16_t*)(vd_base + (size_t)ch * vg_plane_b);
      g[ch] = clamp_i(((int32_t)pg[i0] * wx0 + (int32_t)pg[i1] * wx1 + 8192) >> 14, -32768, 32767);
      d[ch] = clamp_i(((int32_t)pd[i0] * wx0 + (int32_t)pd[i1] * wx1 + 8192) >> 14, -32768, 32767);
    }
    const int32_t sx[4] = {
      (x << 8) + ((g[0] * C.scale_a_q + half_a) >> C.sh_a),
      (x << 8) + ((g[2] * C.scale_b_q + half_b) >> C.sh_b),
      (x << 8) + ((d[0] * C.scale_a_q + half_a) >> C.sh_a),
      (x << 8) + ((d[2] * C.scale_b_q + half_b) >> C.sh_b),
    };
    const int32_t sy[4] = {
      (y << 8) + ((g[1] * C.scale_a_q + half_a) >> C.sh_a),
      (y << 8) + ((g[3] * C.scale_b_q + half_b) >> C.sh_b),
      (y << 8) + ((d[1] * C.scale_a_q + half_a) >> C.sh_a),
      (y << 8) + ((d[3] * C.scale_b_q + half_b) >> C.sh_b),
    };

    bool oob = false;
    auto check_slot = [&](int iy, int h, int w0, int w1, int R) -> int {
      if (iy < 0 || iy >= h) return R;
      if (iy < w0 || iy >= w1) { oob = true; return R; }
      return iy & (R - 1);
    };

    int16_t col[4][4];
    int32_t l[4];
    for (int k = 0; k < 4; k++) {
      const int ix0 = sx[k] >> 8, fx = sx[k] & 255;
      const int iy0 = sy[k] >> 8, fy = sy[k] & 255;
      const int cx0 = clamp_i(ix0 + 1, 0, C.img_w + 1);
      const int cx1 = clamp_i(ix0 + 2, 0, C.img_w + 1);
      const int r0 = check_slot(iy0, C.img_h, st.win_y0, st.win_y1, C.R);
      const int r1 = check_slot(iy0 + 1, C.img_h, st.win_y0, st.win_y1, C.R);
      const uint8_t* ring = (k & 1) ? C.cur_ring : C.prev_ring;
      const uint8_t* p00 = ring + (size_t)r0 * (size_t)C.img_rsw + (size_t)cx0 * 4u;
      const uint8_t* p10 = ring + (size_t)r0 * (size_t)C.img_rsw + (size_t)cx1 * 4u;
      const uint8_t* p01 = ring + (size_t)r1 * (size_t)C.img_rsw + (size_t)cx0 * 4u;
      const uint8_t* p11 = ring + (size_t)r1 * (size_t)C.img_rsw + (size_t)cx1 * 4u;
      const int32_t ifx = 256 - fx, fy_q15 = fy << 7;
      for (int ch = 0; ch < 4; ch++) {
        const int32_t top = ((int32_t)p00[ch] * ifx + (int32_t)p10[ch] * fx + 2) >> 2;
        const int32_t bot = ((int32_t)p01[ch] * ifx + (int32_t)p11[ch] * fx + 2) >> 2;
        col[k][ch] = (int16_t)(top + (((bot - top) * fy_q15 + 16384) >> 15));
      }

      const int32_t lx_q12 = (int32_t)(((int64_t)((sx[k] + 128) << 8) * (int64_t)C.rx_q28) >> 32) - 2048;
      const int32_t ly_q12 = (int32_t)(((int64_t)((sy[k] + 128) << 8) * (int64_t)C.ry_q28) >> 32) - 2048;
      const int lix0 = lx_q12 >> 12, lfx = lx_q12 & 4095;
      const int liy0 = ly_q12 >> 12, lfy = ly_q12 & 4095;
      const int lc = (lix0 >= -1 && lix0 < C.ow) ? (lix0 + 1) : (C.ow + 1);
      const int lr0 = check_slot(liy0, C.oh, st.db_y0, st.db_y1, C.R_db);
      const int lr1 = check_slot(liy0 + 1, C.oh, st.db_y0, st.db_y1, C.R_db);
      const uint32_t w0 = *(const uint32_t*)(C.db_ring[k] + (size_t)lr0 * (size_t)C.db_rsw + (size_t)lc * 4u);
      const uint32_t w1 = *(const uint32_t*)(C.db_ring[k] + (size_t)lr1 * (size_t)C.db_rsw + (size_t)lc * 4u);
      const int32_t t00 = (int16_t)(w0 & 0xFFFFu), t10 = (int16_t)(w0 >> 16);
      const int32_t t01 = (int16_t)(w1 & 0xFFFFu), t11 = (int16_t)(w1 >> 16);
      const int32_t v0 = ((t00 << 12) + (t10 - t00) * lfx + 2048) >> 12;
      const int32_t v1 = ((t01 << 12) + (t11 - t01) * lfx + 2048) >> 12;
      l[k] = ((v0 << 12) + (v1 - v0) * lfy + 2048) >> 12;
    }

    if (oob) {
      gen_pixel_ddr_from_gd(C, x, y, g, d, out_row + (size_t)x * 4u);
    } else {
      int32_t m = l[0];
      if (l[1] > m) m = l[1];
      if (l[2] > m) m = l[2];
      if (l[3] > m) m = l[3];
      int32_t wt[4];
      for (int k = 0; k < 4; k++) {
        const int32_t wk = exp_neg_q15_scalar(l[k] - m);
        const int32_t tk = (k & 1) ? C.t2_q15 : C.t1_q15;
        wt[k] = (wk * tk + 16384) >> 15;
      }
      int32_t a[4];
      norm_weights_q13_scalar(wt, a);
      for (int ch = 0; ch < 4; ch++) {
        int32_t acc = 0;
        for (int k = 0; k < 4; k++) acc += ((int32_t)col[k][ch] * (a[k] << 1) + 16384) >> 15;
        out_row[(size_t)x * 4u + (size_t)ch] = (uint8_t)clamp_i((acc + 16) >> 5, 0, 255);
      }
    }
  }
#endif
}

static inline void gen_run_subtask(GenCtx& C, int phase, int sub, int worker) {
  const int s = phase >> 1;
  const GenStrip& st = C.strips[s];
  if ((phase & 1) == 0) {
    // Load phase for strip s
    int idx = sub;
    if (s == 0) {
      if (idx == 0) {
        // Zero the dedicated black border rows R and R_db
        memset(C.prev_ring + (size_t)C.R * (size_t)C.img_rsw, 0, (size_t)C.img_rsw);
        memset(C.cur_ring + (size_t)C.R * (size_t)C.img_rsw, 0, (size_t)C.img_rsw);
        for (int k = 0; k < 4; k++)
          memset(C.db_ring[k] + (size_t)C.R_db * (size_t)C.db_rsw, 0, (size_t)C.db_rsw);
        return;
      }
      idx--;
    }
    const int n_img_rows = st.load_y1 - st.load_y0;
    const int n_img_tasks = (n_img_rows + 3) >> 2;
    if (idx < n_img_tasks) {
      const int r0 = st.load_y0 + idx * 4;
      const int r1 = r0 + 4 < st.load_y1 ? r0 + 4 : st.load_y1;
      for (int r = r0; r < r1; r++) {
        const int slot = r & (C.R - 1);
#ifdef __hexagon__
        if (r + 1 < r1) {
          l2fetch_row(C.prev + (size_t)(r + 1) * (size_t)C.prev_stride, (uint32_t)C.prev_stride, (uint32_t)C.img_w * 4u, 1u);
          l2fetch_row(C.cur + (size_t)(r + 1) * (size_t)C.cur_stride, (uint32_t)C.cur_stride, (uint32_t)C.img_w * 4u, 1u);
        }
#endif
        copy_rgba_row_to_vtcm(C.prev_ring + (size_t)slot * (size_t)C.img_rsw,
                              C.prev + (size_t)r * (size_t)C.prev_stride, C.img_w);
        copy_rgba_row_to_vtcm(C.cur_ring + (size_t)slot * (size_t)C.img_rsw,
                              C.cur + (size_t)r * (size_t)C.cur_stride, C.img_w);
      }
    } else {
      const int dr = st.db_load0 + (idx - n_img_tasks);
      const int slot = dr & (C.R_db - 1);
      const int row_b = 4 * C.ps16;
      for (int k = 0; k < 4; k++) {
        const uint16_t* sr = (const uint16_t*)(C.outdb + (size_t)dr * (size_t)row_b + (size_t)k * (size_t)C.ps16);
        copy_outdb_row_to_vtcm((uint32_t*)(C.db_ring[k] + (size_t)slot * (size_t)C.db_rsw), sr, C.ow);
      }
    }
  } else {
    // Compute phase for strip s: output row sy0 + sub
    gen_compute_row(C, st, st.sy0 + sub, worker);
  }
}

// Lock-free multi-worker loop (1..T threads; safe even if only 1 thread runs).
static inline void gen_worker_loop(GenCtx* C, int worker) {
  for (;;) {
    const int p = __atomic_load_n(&C->cur_phase, __ATOMIC_ACQUIRE);
    if (p >= C->n_phases) return;
    const int total = C->phases[p].total;
    if (total == 0) {
      int exp = p;
      __atomic_compare_exchange_n(&C->cur_phase, &exp, p + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
      continue;
    }
    const int sub = __atomic_fetch_add(&C->phases[p].next, 1, __ATOMIC_RELAXED);
    if (sub < total) {
      gen_run_subtask(*C, p, sub, worker);
      if (__atomic_add_fetch(&C->phases[p].done, 1, __ATOMIC_ACQ_REL) == total) {
        __atomic_store_n(&C->cur_phase, p + 1, __ATOMIC_RELEASE);
      }
    } else {
      for (volatile int k = 0; k < 16; k++) {}
    }
  }
}

}  // namespace tf_gen
