// SPDX-License-Identifier: GPL-3.0-or-later
// mip_rgba_hvx.h -- LSFG 255_mipmaps (linear RGBA8 -> 7-level R8 Rec.601 luma pyramid) for Hexagon HVX 128B and host C++.
//
// Exact semantics of 255_mipmaps:
//   - Level 0 (flow_w x flow_h): sample input RGBA8 (img_w x img_h, stride src_stride) at
//       sx = (x + 0.5) * ris - 0.5, sy = (y + 0.5) * ris - 0.5
//     bilinearly with CLAMP_TO_BORDER black (0, 0, 0, 0), then Rec.601 luma Y = 0.299*R + 0.587*G + 0.114*B.
//     Because luma is linear and border black has luma 0, luma(bilinear(RGB)) == bilinear(luma(RGB)).
//     Luma is computed in Q8 U16 (0..65280) with 16-bit Rec.601 weights (error < 0.002 U8 LSB).
//   - Fast 1:1 path (flow_w == img_w && flow_h == img_h && |ris - 1.0f| < 1e-5f): direct RGBA8 -> Q8 luma, no resample.
//   - Levels 1..6 ((flow_w >> L) x (flow_h >> L)): hierarchical 2x2 averages of Q8 level-0 values inside independent
//     64-row vertical stripes (disjoint output rows across all 7 levels, zero cross-worker synchronization).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef __hexagon__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

namespace tf_mip {

constexpr int MIP_LEVELS = 7;

static inline size_t round128(size_t n) { return (n + 127u) & ~(size_t)127u; }
static inline int round64_i(int n) { return (n + 63) & ~63; }

static inline int floor_i(float x) {
  const int i = (int)x;
  return (x < (float)i) ? (i - 1) : i;
}

static inline float abs_f(float x) { return x < 0.0f ? -x : x; }

#ifdef __hexagon__
static inline void l2fetch_row(const void* p, uint32_t stride, uint32_t width, uint32_t rows) {
  if (!p || !width || !rows) return;
  const uint64_t ctl = ((uint64_t)stride << 32) | ((uint64_t)(width > 65535u ? 65535u : width) << 16) | rows;
  __asm__ __volatile__("l2fetch(%0,%1)" : : "r"(p), "r"(ctl) : "memory");
}
#endif

struct MipRgbaPlan {
  const uint8_t* src;
  int src_stride;
  int img_w, img_h;
  int flow_w, flow_h;
  float ris;
  int fast_1to1;
  uint8_t* mip[MIP_LEVELS];
  int wL[MIP_LEVELS], hL[MIP_LEVELS];
  int n_stripes;
  // Shared horizontal tap table (padded to w0_p64, stored in scratch/VTCM when !fast_1to1)
  int w0_p64;
  uint16_t* h_off0;
  uint16_t* h_off1;
  uint16_t* h_w0;
  uint16_t* h_w1;
  // Per-worker scratch layout inside caller's VTCM/scratch arena
  uint8_t* work_base;
  size_t work_stride;
  int src_luma_elems;   // round64(img_w + 2)
  size_t hold_off[MIP_LEVELS - 1];
  size_t cur_off;
  size_t tmp_off;
  size_t src0_off;
  size_t src1_off;
  size_t zero_off;
  size_t gd_off;
};

static inline size_t mip_rgba_worker_bytes(int img_w, int flow_w, int fast_1to1, MipRgbaPlan* out_layout) {
  size_t o = 0;
  auto carve = [&](size_t bytes) -> size_t {
    const size_t r = o;
    o += round128(bytes);
    return r;
  };
  const int w0_p64 = round64_i(flow_w);
  const size_t cur_off = carve((size_t)(w0_p64 + 64) * 2u);
  const size_t tmp_off = carve((size_t)(w0_p64 + 64) * 2u);
  size_t hold_off[MIP_LEVELS - 1];
  for (int L = 0; L < MIP_LEVELS - 1; L++) {
    const int wL = flow_w >> L;
    hold_off[L] = carve((size_t)(round64_i(wL) + 64) * 2u);
  }
  size_t src0_off = 0, src1_off = 0, zero_off = 0, gd_off = 0;
  const int src_elems = round64_i(img_w + 2);
  if (!fast_1to1) {
    src0_off = carve((size_t)src_elems * 2u + 128u);
    src1_off = carve((size_t)src_elems * 2u + 128u);
    zero_off = carve((size_t)src_elems * 2u + 128u);
    gd_off = carve(4u * 128u);
  }
  if (out_layout) {
    out_layout->src_luma_elems = src_elems;
    out_layout->cur_off = cur_off;
    out_layout->tmp_off = tmp_off;
    for (int L = 0; L < MIP_LEVELS - 1; L++) out_layout->hold_off[L] = hold_off[L];
    out_layout->src0_off = src0_off;
    out_layout->src1_off = src1_off;
    out_layout->zero_off = zero_off;
    out_layout->gd_off = gd_off;
  }
  return o;
}

static inline size_t mip_rgba_scratch_bytes(int img_w, int flow_w, int fast_1to1, int threads) {
  const int w0_p64 = round64_i(flow_w);
  size_t shared = 0;
  if (!fast_1to1) shared = 4u * round128((size_t)w0_p64 * 2u);
  const size_t per_w = mip_rgba_worker_bytes(img_w, flow_w, fast_1to1, nullptr);
  return shared + (size_t)threads * per_w + 128u;
}

// Initialize plan and precompute horizontal tap table in scratch (must be 128-byte aligned, >= mip_rgba_scratch_bytes).
// Returns true on success, false if scratch is too small or inputs are invalid.
static inline bool mip_rgba_plan_init(MipRgbaPlan& P, const uint8_t* src, int src_stride,
                                      int img_w, int img_h, int flow_w, int flow_h, float ris,
                                      uint8_t* const mip[MIP_LEVELS],
                                      uint8_t* scratch, size_t scratch_bytes, int threads) {
  if (!src || !scratch || img_w < 1 || img_h < 1 || flow_w < 1 || flow_h < 1 || threads < 1) return false;
  if (src_stride < img_w * 4 || !(ris > 0.0f) || img_w > 16384) return false;
  memset(&P, 0, sizeof(P));
  P.src = src;
  P.src_stride = src_stride;
  P.img_w = img_w;
  P.img_h = img_h;
  P.flow_w = flow_w;
  P.flow_h = flow_h;
  P.ris = ris;
  P.fast_1to1 = (flow_w == img_w && flow_h == img_h && abs_f(ris - 1.0f) < 1e-5f) ? 1 : 0;
  for (int L = 0; L < MIP_LEVELS; L++) {
    P.mip[L] = mip[L];
    P.wL[L] = flow_w >> L;
    P.hL[L] = flow_h >> L;
  }
  P.n_stripes = (flow_h + 63) >> 6;
  P.w0_p64 = round64_i(flow_w);

  const uintptr_t aligned = ((uintptr_t)scratch + 127u) & ~(uintptr_t)127u;
  const size_t align_pad = (size_t)(aligned - (uintptr_t)scratch);
  if (align_pad >= scratch_bytes) return false;
  uint8_t* p = (uint8_t*)aligned;
  size_t rem = scratch_bytes - align_pad;

  if (!P.fast_1to1) {
    const size_t tab_b = round128((size_t)P.w0_p64 * 2u);
    if (rem < 4u * tab_b) return false;
    P.h_off0 = (uint16_t*)p; p += tab_b;
    P.h_off1 = (uint16_t*)p; p += tab_b;
    P.h_w0 = (uint16_t*)p; p += tab_b;
    P.h_w1 = (uint16_t*)p; p += tab_b;
    rem -= 4u * tab_b;
    for (int x = 0; x < P.w0_p64; x++) {
      if (x < flow_w) {
        const float sx = ((float)x + 0.5f) * ris - 0.5f;
        const int ix0 = floor_i(sx);
        const int ix1 = ix0 + 1;
        const float fx = sx - (float)ix0;
        int w1 = (int)(fx * 256.0f + 0.5f);
        if (w1 < 0) w1 = 0;
        if (w1 > 256) w1 = 256;
        const int i0 = (ix0 >= 0 && ix0 < img_w) ? (ix0 + 1) : 0;
        const int i1 = (ix1 >= 0 && ix1 < img_w) ? (ix1 + 1) : 0;
        P.h_off0[x] = (uint16_t)(i0 * 2);
        P.h_off1[x] = (uint16_t)(i1 * 2);
        P.h_w1[x] = (uint16_t)w1;
        P.h_w0[x] = (uint16_t)(256 - w1);
      } else {
        P.h_off0[x] = 0;
        P.h_off1[x] = 0;
        P.h_w0[x] = 256;
        P.h_w1[x] = 0;
      }
    }
  }
  P.work_stride = mip_rgba_worker_bytes(img_w, flow_w, P.fast_1to1, &P);
  if (rem < (size_t)threads * P.work_stride) return false;
  P.work_base = p;
  return true;
}

// Linear RGBA8 row (w pixels, no over-read past w*4 bytes) -> Q8 Rec.601 luma (0..65280).
// Exact bit-identical integer arithmetic on Hexagon HVX and host C++:
//   0.299*65536 = 19595 = 76*256 + 139
//   0.587*65536 = 38470 = 150*256 + 70
//   0.114*65536 = 7471  = 29*256 + 47   (sum = 65536)
static inline void rgba_row_to_luma_q8(const uint8_t* rgba, int w, uint16_t* dst) {
  int x = 0;
#ifdef __hexagon__
  const HVX_Vector w_hi = Q6_V_vsplat_R(0x001D964C);  // bytes: 76, 150, 29, 0
  const HVX_Vector w_lo = Q6_V_vsplat_R(0x002F468B);  // bytes: 139, 70, 47, 0
  const HVX_Vector c128 = Q6_V_vsplat_R(128);
  for (; x + 64 <= w; x += 64) {
    const HVX_Vector p0 = *(const HVX_UVector*)(rgba + (size_t)x * 4u);
    const HVX_Vector p1 = *(const HVX_UVector*)(rgba + (size_t)x * 4u + 128u);
    const HVX_Vector hi0 = Q6_Vuw_vrmpy_VubVub(p0, w_hi);
    const HVX_Vector lo0 = Q6_Vuw_vrmpy_VubVub(p0, w_lo);
    const HVX_Vector y0 = Q6_Vw_vadd_VwVw(hi0, Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(lo0, c128), 8));
    const HVX_Vector hi1 = Q6_Vuw_vrmpy_VubVub(p1, w_hi);
    const HVX_Vector lo1 = Q6_Vuw_vrmpy_VubVub(p1, w_lo);
    const HVX_Vector y1 = Q6_Vw_vadd_VwVw(hi1, Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(lo1, c128), 8));
    *(HVX_UVector*)(dst + x) = Q6_Vh_vpacke_VwVw(y1, y0);
  }
#endif
  for (; x < w; x++) {
    const uint32_t R = rgba[(size_t)x * 4u + 0u];
    const uint32_t G = rgba[(size_t)x * 4u + 1u];
    const uint32_t B = rgba[(size_t)x * 4u + 2u];
    dst[x] = (uint16_t)((76u * R + 150u * G + 29u * B) + ((139u * R + 70u * G + 47u * B + 128u) >> 8));
  }
}

// Store Q8 U16 luma row -> U8 R8 row (exact w bytes written, never past dst + w).
static inline void store_luma_u8_row(const uint16_t* q8, uint8_t* dst, int w) {
  int x = 0;
#ifdef __hexagon__
  const HVX_Vector c128h = Q6_Vh_vsplat_R(128);
  for (; x + 128 <= w; x += 128) {
    const HVX_Vector a = *(const HVX_Vector*)(q8 + x);
    const HVX_Vector b = *(const HVX_Vector*)(q8 + x + 64);
    const HVX_Vector ua = Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(a, c128h), 8);
    const HVX_Vector ub = Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(b, c128h), 8);
    *(HVX_UVector*)(dst + x) = Q6_Vb_vpacke_VhVh(ub, ua);
  }
#endif
  for (; x < w; x++) dst[x] = (uint8_t)(((uint32_t)q8[x] + 128u) >> 8);
}

// Unbiased 2x2 average of two Q8 U16 rows (r0, r1, >= 2*ow elems) -> dst (ow elems).
// Vertical floor avg + horizontal round-up avg: zero systematic bias, bit-identical HVX vs host.
static inline void downsample_2x2_q8(const uint16_t* r0, const uint16_t* r1, uint16_t* dst, int ow) {
  int x = 0;
#ifdef __hexagon__
  for (; x + 64 <= ow; x += 64) {
    HVX_Vector a0 = *(const HVX_Vector*)(r0 + 2 * x);
    const HVX_Vector b0 = *(const HVX_Vector*)(r1 + 2 * x);
    // Pin a0/a1 out of .cur folding so clang-18's packetizer always picks b0/b1 deterministically.
    __asm__("" : "+v"(a0));
    const HVX_Vector v0 = Q6_Vuh_vavg_VuhVuh(a0, b0);
    HVX_Vector a1 = *(const HVX_Vector*)(r0 + 2 * x + 64);
    const HVX_Vector b1 = *(const HVX_Vector*)(r1 + 2 * x + 64);
    __asm__("" : "+v"(a1));
    const HVX_Vector v1 = Q6_Vuh_vavg_VuhVuh(a1, b1);
    const HVX_VectorPair d = Q6_W_vdeal_VVR(v1, v0, -2);
    *(HVX_Vector*)(dst + x) = Q6_Vuh_vavg_VuhVuh_rnd(Q6_V_lo_W(d), Q6_V_hi_W(d));
  }
#endif
  for (; x < ow; x++) {
    const uint32_t a = ((uint32_t)r0[2 * x] + (uint32_t)r1[2 * x]) >> 1;
    const uint32_t b = ((uint32_t)r0[2 * x + 1] + (uint32_t)r1[2 * x + 1]) >> 1;
    dst[x] = (uint16_t)((a + b + 1u) >> 1);
  }
}

// Bilinearly resample two VTCM luma rows (row0, row1 with black border at index 0) -> dst (flow_w Q8 U16).
static inline void resample_luma_row_q8(const MipRgbaPlan& P, const uint16_t* row0, const uint16_t* row1,
                                        int wy0, int wy1, uint16_t* dst, uint8_t* gd_ptr) {
#ifdef __hexagon__
  const uint32_t base0 = (uint32_t)(uintptr_t)row0;
  const uint32_t base1 = (uint32_t)(uintptr_t)row1;
  const uint32_t region = (uint32_t)((P.img_w + 2) * 2 - 1);
  HVX_Vector* gd = (HVX_Vector*)gd_ptr;
  const HVX_Vector v_wy0 = Q6_Vh_vsplat_R((int16_t)wy0);
  const HVX_Vector v_wy1 = Q6_Vh_vsplat_R((int16_t)wy1);
  const HVX_Vector c128 = Q6_V_vsplat_R(128);
  for (int x = 0; x < P.w0_p64; x += 64) {
    const HVX_Vector off0 = *(const HVX_Vector*)(P.h_off0 + x);
    const HVX_Vector off1 = *(const HVX_Vector*)(P.h_off1 + x);
    const HVX_Vector wx0 = *(const HVX_Vector*)(P.h_w0 + x);
    const HVX_Vector wx1 = *(const HVX_Vector*)(P.h_w1 + x);
    Q6_vgather_ARMVh(gd + 0, base0, region, off0);
    Q6_vgather_ARMVh(gd + 1, base0, region, off1);
    Q6_vgather_ARMVh(gd + 2, base1, region, off0);
    Q6_vgather_ARMVh(gd + 3, base1, region, off1);
    const HVX_Vector t00 = gd[0], t10 = gd[1], t01 = gd[2], t11 = gd[3];
    const HVX_VectorPair vl = Q6_Wuw_vmpyacc_WuwVuhVuh(Q6_Wuw_vmpy_VuhVuh(t00, v_wy0), t01, v_wy1);
    const HVX_Vector v0 = Q6_Vuh_vasr_VwVwR_sat(Q6_Vw_vadd_VwVw(Q6_V_hi_W(vl), c128), Q6_Vw_vadd_VwVw(Q6_V_lo_W(vl), c128), 8);
    const HVX_VectorPair vr = Q6_Wuw_vmpyacc_WuwVuhVuh(Q6_Wuw_vmpy_VuhVuh(t10, v_wy0), t11, v_wy1);
    const HVX_Vector v1 = Q6_Vuh_vasr_VwVwR_sat(Q6_Vw_vadd_VwVw(Q6_V_hi_W(vr), c128), Q6_Vw_vadd_VwVw(Q6_V_lo_W(vr), c128), 8);
    const HVX_VectorPair vh = Q6_Wuw_vmpyacc_WuwVuhVuh(Q6_Wuw_vmpy_VuhVuh(v0, wx0), v1, wx1);
    *(HVX_Vector*)(dst + x) = Q6_Vuh_vasr_VwVwR_sat(Q6_Vw_vadd_VwVw(Q6_V_hi_W(vh), c128), Q6_Vw_vadd_VwVw(Q6_V_lo_W(vh), c128), 8);
  }
#else
  (void)gd_ptr;
  for (int x = 0; x < P.flow_w; x++) {
    const uint32_t i0 = (uint32_t)(P.h_off0[x] >> 1);
    const uint32_t i1 = (uint32_t)(P.h_off1[x] >> 1);
    const uint32_t t00 = row0[i0], t10 = row0[i1];
    const uint32_t t01 = row1[i0], t11 = row1[i1];
    const uint32_t v0 = (t00 * (uint32_t)wy0 + t01 * (uint32_t)wy1 + 128u) >> 8;
    const uint32_t v1 = (t10 * (uint32_t)wy0 + t11 * (uint32_t)wy1 + 128u) >> 8;
    dst[x] = (uint16_t)((v0 * (uint32_t)P.h_w0[x] + v1 * (uint32_t)P.h_w1[x] + 128u) >> 8);
  }
#endif
}

// Process one 64-row vertical stripe (stripe_idx in 0..P.n_stripes-1) on worker `worker`.
// Writes disjoint rows of mip[0..6] directly.
static inline void mip_rgba_stripe(const MipRgbaPlan& P, int stripe_idx, int worker) {
  uint8_t* const wbuf = P.work_base + (size_t)worker * P.work_stride;
  uint16_t* const cur0 = (uint16_t*)(wbuf + P.cur_off);
  uint16_t* const tmp = (uint16_t*)(wbuf + P.tmp_off);
  uint16_t* hold[MIP_LEVELS - 1];
  for (int L = 0; L < MIP_LEVELS - 1; L++) hold[L] = (uint16_t*)(wbuf + P.hold_off[L]);

  // 2-row source luma cache for general bilinear resample path
  uint16_t* src_cache[2] = {nullptr, nullptr};
  uint16_t* zero_luma = nullptr;
  uint8_t* gd_ptr = nullptr;
  int cache_y[2] = {-1000000, -1000000};
  int cache_next = 0;
  if (!P.fast_1to1) {
    src_cache[0] = (uint16_t*)(wbuf + P.src0_off);
    src_cache[1] = (uint16_t*)(wbuf + P.src1_off);
    zero_luma = (uint16_t*)(wbuf + P.zero_off);
    gd_ptr = wbuf + P.gd_off;
    memset(zero_luma, 0, (size_t)P.src_luma_elems * 2u);
    src_cache[0][0] = 0; src_cache[0][P.img_w + 1] = 0;
    src_cache[1][0] = 0; src_cache[1][P.img_w + 1] = 0;
  }

  auto get_src_row = [&](int iy) -> const uint16_t* {
    if (iy < 0 || iy >= P.img_h) return zero_luma;
    if (cache_y[0] == iy) return src_cache[0];
    if (cache_y[1] == iy) return src_cache[1];
    const int slot = cache_next;
    cache_next ^= 1;
    cache_y[slot] = iy;
#ifdef __hexagon__
    if (iy + 1 < P.img_h)
      l2fetch_row(P.src + (size_t)(iy + 1) * (size_t)P.src_stride, (uint32_t)P.src_stride, (uint32_t)P.img_w * 4u, 1u);
#endif
    rgba_row_to_luma_q8(P.src + (size_t)iy * (size_t)P.src_stride, P.img_w, src_cache[slot] + 1);
    return src_cache[slot];
  };

  const int y_base = stripe_idx << 6;
  int rows = P.flow_h - y_base;
  if (rows > 64) rows = 64;
  if (rows <= 0) return;

  for (int r = 0; r < rows; r++) {
    const int y = y_base + r;
    if (P.fast_1to1) {
#ifdef __hexagon__
      if (y + 1 < y_base + rows)
        l2fetch_row(P.src + (size_t)(y + 1) * (size_t)P.src_stride, (uint32_t)P.src_stride, (uint32_t)P.img_w * 4u, 1u);
#endif
      rgba_row_to_luma_q8(P.src + (size_t)y * (size_t)P.src_stride, P.flow_w, cur0);
    } else {
      const float sy = ((float)y + 0.5f) * P.ris - 0.5f;
      const int iy0 = floor_i(sy);
      const float fy = sy - (float)iy0;
      int wy1 = (int)(fy * 256.0f + 0.5f);
      if (wy1 < 0) wy1 = 0;
      if (wy1 > 256) wy1 = 256;
      const int wy0 = 256 - wy1;
      const uint16_t* r0 = get_src_row(iy0);
      const uint16_t* r1 = get_src_row(iy0 + 1);
      resample_luma_row_q8(P, r0, r1, wy0, wy1, cur0, gd_ptr);
    }

    // Store level 0
    if (P.mip[0] && P.wL[0] > 0)
      store_luma_u8_row(cur0, P.mip[0] + (size_t)y * (size_t)P.wL[0], P.wL[0]);

    // Streaming binary carry-chain for levels 1..6
    const uint16_t* cur = cur0;
    uint16_t* dst_buf = tmp;
    for (int L = 0; L < MIP_LEVELS - 1; L++) {
      const int w_in = P.wL[L];
      const int w_out = P.wL[L + 1];
      if (w_out <= 0 || P.hL[L + 1] <= 0) break;
      if (((r >> L) & 1) == 0) {
        memcpy(hold[L], cur, (size_t)w_in * 2u);
        break;
      }
      downsample_2x2_q8(hold[L], cur, dst_buf, w_out);
      const int y_out = y >> (L + 1);
      if (y_out < P.hL[L + 1] && P.mip[L + 1])
        store_luma_u8_row(dst_buf, P.mip[L + 1] + (size_t)y_out * (size_t)w_out, w_out);
      // Ping-pong between cur0 and tmp as we climb up levels
      cur = dst_buf;
      dst_buf = (dst_buf == tmp) ? cur0 : tmp;
    }
  }
}

}  // namespace tf_mip
