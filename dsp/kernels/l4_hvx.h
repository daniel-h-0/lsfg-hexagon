// SPDX-License-Identifier: GPL-3.0-or-later
// LSFG 4's kernels for HVX (Hexagon V73, 128-byte vectors): the same bytes as namespace ref of l4_spec.h, which defines them.
// One vector is the same four channels of 32 pixels, or 32 pairs of 16-bit values. With L4_ASM the inner loops of the
// convolutions and of the matching are the generated blocks of l4_asm.h; without it, the intrinsics here.
#pragma once
#include "l4_spec.h"

#ifdef __hexagon__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#define L4_BASE(p) (uint32_t)(uintptr_t)(p)
#else                                // the SDK's emulation library, for tests on a PC
#include "hexagon_types.h"
#include "hexagon_protos.h"
#include "hvx_hexagon_protos.h"
#define L4_BASE(p) (const uint8_t*)(p)
#undef Q6_vgather_ARMVw              // (the library's goes through a global: not for threads)
inline void Q6_vgather_ARMVw(HVX_Vector* to, const uint8_t* base, int last, HVX_Vector at) {
  uint32_t o[32], v[32];
  memcpy(o, &at, 128);
  for (int k = 0; k < 32; k++) { v[k] = 0; if (o[k] <= (uint32_t)last) memcpy(&v[k], base + (o[k] & ~3u), 4); }
  memcpy((void*)to, v, 128);
}
#endif

#ifdef L4_ASM
#include "l4_asm.h"
#endif

namespace l4 {
namespace hvx {
typedef HVX_Vector V;
typedef HVX_VectorPair VV;
typedef HVX_VectorPred Q;

#ifdef __hexagon__
inline V loadu(const void* p) { return *(const HVX_UVector*)p; }
inline void fetch(const uint8_t* p, int stride, int width, int rows) {
  const uint64_t ctl = ((uint64_t)(uint32_t)stride << 32) | ((uint64_t)(uint32_t)width << 16) | (uint32_t)rows;
  __asm__ __volatile__("l2fetch(%0,%1)" : : "r"(p), "r"(ctl) : "memory");
}
inline void rest() { __asm__ __volatile__("pause(#64)"); }           // (the other threads get the cycles)
#else
inline V loadu(const void* p) { V v; memcpy((void*)&v, p, 128); return v; }
inline void fetch(const uint8_t*, int, int, int) {}
inline void rest() { ref::rest(); }
#endif
inline V load(const void* p) { return *(const V*)p; }
inline void store(void* p, V v) { *(V*)p = v; }
inline Q first(int bytes) { return bytes >= 128 ? Q6_Q_vsetq2_R(128) : Q6_Q_vsetq_R(bytes); }   // bytes > 0
inline V keep(V v, int bytes) { return bytes >= 128 ? v : Q6_V_vmux_QVV(first(bytes), v, Q6_V_vzero()); }

inline void copy_row(const uint8_t* src, int bytes, uint8_t* out) { for (int i = 0; i < bytes; i += 128) store(out + i, load(src + i)); }
inline void zero_row(uint8_t* p, int bytes) { for (int i = 0; i < bytes; i += 128) store(p + i, Q6_V_vzero()); }
// (The last margin is also the next row's first, which another worker may be clearing: zeros over zeros, and nobody reads it yet.)
inline void clear_margins(uint8_t* row, int ps, int planes) { for (int g = 0; g <= planes; g++) store(row + (ptrdiff_t)g * ps - MARGIN, Q6_V_vzero()); }

// (a (128 - u) + b u + 64) >> 7 for every byte; w = (u, 128 - u)
inline V lerp8(V a, V b, VV w) { const VV p = Q6_Wh_vmpa_WubWub(Q6_W_vcombine_VV(b, a), w); return Q6_Vub_vasr_VhVhR_rnd_sat(Q6_V_hi_W(p), Q6_V_lo_W(p), 7); }
// the same for 16-bit values, shifted by sh
inline V lerp16(V a, V b, V wa, V wb, int sh) {
  const VV p = Q6_Ww_vmpyacc_WwVhVh(Q6_Ww_vmpy_VhVh(a, wa), b, wb);
  return Q6_Vh_vasr_VwVwR_rnd_sat(Q6_V_hi_W(p), Q6_V_lo_W(p), sh);
}

// ---- four outputs' sums to bytes ---------------------------------------------------------------------------------------------
struct Scale { V q[2], S[2]; int up; };                                    // of outputs 0 and 2 by halfwords, and of 1 and 3
inline V two(int a, int b) { return Q6_V_vsplat_R((b << 16) | (a & 0xFFFF)); }
inline Scale scale_of(const Scaling& s, int o, int n) {                    // n: the outputs there are; the others' sums are zero
  Scale r; r.up = s.up;
  for (int j = 0; j < 2; j++) {
    const int a = o + j, b = o + j + 2;
    r.q[j] = two(a < n ? s.q[a] + s.up - 1 : 0, b < n ? s.q[b] + s.up - 1 : 0); r.S[j] = two(a < n ? s.S[a] : 0, b < n ? s.S[b] : 0);
  }
  return r;
}
inline V to_bytes(const V a[4], const Scale& s) {
  V h[2];
  for (int j = 0; j < 2; j++) {                                            // (sum >> (q - 1)) | 1 = 2 t + 1; below zero it is 1, which gives 0
    const VV p = Q6_W_vcombine_VV(Q6_Vw_vasl_VwR(a[j + 2], s.up), Q6_Vw_vasl_VwR(a[j], s.up));
    h[j] = Q6_Vuh_vmpy_VuhVuh_rs16(Q6_V_vor_VV(Q6_Vuh_vasr_WwVuh_sat(p, s.q[j]), Q6_V_vsplat_R(0x00010001)), s.S[j]);
  }
  return Q6_Vub_vsat_VhVh(h[1], h[0]);
}

// ---- convolution rows --------------------------------------------------------------------------------------------------------
inline void keep_planes(uint8_t* out, int ps, int planes, int left) {     // a row's last 32 pixels: zeros past its end
  if (left >= 128) return;
  const Q in = Q6_Q_vsetq_R(left);
#ifdef __hexagon__
  V zero; __asm__("%0 = vxor(%0,%0)" : "=v"(zero));   // (one from before the blocks, which use every vector register, would come from the stack)
#else
  const V zero = Q6_V_vzero();
#endif
  for (int g = 0; g < planes; g++, out += ps) store(out, Q6_V_vmux_QVV(in, load(out), zero));
}
#ifdef L4_ASM
inline void conv_u8(const Layer& l, const uint8_t* const* p, uint8_t* out, int ps, int W, const uint8_t* add, int addps, const int32_t* acc0, int step) {
  typedef int (*Fn)(const uint8_t* const*, int, const int32_t*, const uint8_t*, uint8_t*, int, int);
  static const Fn of[] = {block::conv_1s_8, block::conv_2_8, block::conv_2s_8, block::conv_2s_16, block::conv_2s1_16, block::conv_4_16, block::conv_4x_16, block::conv_4s_16};   // [Form]
  const int end = 4 * W - 128;       // the blocks go on from x while it is before this; they return where they stopped
  const int x = add ? block::conv_2_8_add(p, 0, l.w, l.wide, out, ps, add, addps, end)
              : acc0 ? block::conv_2s_8_sums(p, 0, l.w, l.wide, out, ps, acc0, step, end) : of[l.form](p, 0, l.w, l.wide, out, ps, end);
  keep_planes(out + x - 128, ps, l.cout / 4, 4 * W - x + 128);
}
inline void conv_s16(const Layer& l, const uint8_t* const* p, uint8_t* out, int ps, int W, const uint8_t* add) {
  int x = 0;
  auto rows = [&](auto two, auto one) { if (W > 32) x = two(4 * W - 384); if (x < 4 * W) x = one(4 * W - 128); };   // 64 pixels at a time, then the odd 32
  if (l.form == P2_1)
    rows([&](int end) { return block::conv_2_1_64(p, x, l.w, l.wide, out, ps, l.q[0], end); },
         [&](int end) { return block::conv_2_1(p, x, l.w, l.wide, out + x, ps, l.q[0], end); });
  else if (l.form == P4_2 && add)
    rows([&](int end) { return block::conv_4_2_add_64(p, x, l.w, l.wide, out, ps, add, l.q[0], end); },
         [&](int end) { return block::conv_4_2_add(p, x, l.w, l.wide, out + x, ps, add + x, l.q[0], end); });
  else if (l.form == P4_2)
    rows([&](int end) { return block::conv_4_2_64(p, x, l.w, l.wide, out, ps, l.q[0], end); },
         [&](int end) { return block::conv_4_2(p, x, l.w, l.wide, out + x, ps, l.q[0], end); });
  else if (add)
    rows([&](int end) { return block::conv_2_2_add_64(p, x, l.w, l.wide, out, ps, add, l.q[0], end); },
         [&](int end) { return block::conv_2_2_add(p, x, l.w, l.wide, out + x, ps, add + x, l.q[0], end); });
  else
    rows([&](int end) { return block::conv_2_2_64(p, x, l.w, l.wide, out, ps, l.q[0], end); },
         [&](int end) { return block::conv_2_2(p, x, l.w, l.wide, out + x, ps, l.q[0], end); });
  keep_planes(out + x - 128, ps, 1, 4 * W - x + 128);
}
#else
inline void conv_u8(const Layer& l, const uint8_t* const* p, uint8_t* out, int ps, int W, const uint8_t* add, int addps, const int32_t* acc0, int step) {
  const uint8_t* t[MAX_TAPS];
  tap_pointers(l, p, t);
  for (int o = 0; o < l.cout; o += 4) {
    const Scale s = scale_of(l, o, l.cout);
    const int32_t* const w = l.w + o;
    for (int x = 0; x < W; x += 32) {
      V a[4];
      for (int j = 0; j < 4; j++) { a[j] = Q6_V_vsplat_R(l.bias[o + j]); if (acc0) a[j] = Q6_Vw_vadd_VwVw(a[j], load(acc0 + (o + j) * step + x)); }
      for (int k = 0; k < l.ntap; k++) {
        const V v = loadu(t[k] + 4 * x);
        for (int j = 0; j < 4; j++) a[j] = Q6_Vw_vrmpyacc_VwVubRb(a[j], v, w[k * l.cout + j]);
      }
      if (add) {                                                           // bytes 0 and 2 of a word are the even and the odd halfwords
        const V b = load(add + (o / 4) * addps + 4 * x);
        for (int j = 0; j < 2; j++) {
          const VV r = Q6_Wuw_vmpyacc_WuwVuhRuh(Q6_W_vcombine_VV(a[j + 2], a[j]), j ? Q6_Vuh_vlsr_VuhR(b, 8) : Q6_V_vand_VV(b, Q6_V_vsplat_R(0x00FF00FF)), l.own[o + j + 2] << 16 | l.own[o + j]);
          a[j] = Q6_V_lo_W(r); a[j + 2] = Q6_V_hi_W(r);
        }
      }
      store(out + (o / 4) * ps + 4 * x, keep(to_bytes(a, s), 4 * (W - x)));
    }
  }
}
inline void conv_s16(const Layer& l, const uint8_t* const* p, uint8_t* out, int, int W, const uint8_t* add) {
  const uint8_t* t[MAX_TAPS];
  tap_pointers(l, p, t);
  const V m = two(l.S[0], l.S[1]);
  const int n = l.cout;
  for (int x = 0; x < W; x += 32) {
    V a = Q6_V_vsplat_R(l.bias[0]), b = Q6_V_vsplat_R(l.bias[1]);
    for (int k = 0; k < l.ntap; k++) {
      const V v = loadu(t[k] + 4 * x);
      a = Q6_Vw_vrmpyacc_VwVubRb(a, v, l.w[k * n]);
      if (n > 1) b = Q6_Vw_vrmpyacc_VwVubRb(b, v, l.w[k * n + 1]);
    }
    V r = Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vh_vasr_VwVwR_sat(b, a, l.q[0]), m);
    if (add) r = Q6_Vh_vadd_VhVh_sat(r, load(add + 4 * x));
    store(out + 4 * x, keep(r, 4 * (W - x)));
  }
}
#endif

// ---- stride 2 ----------------------------------------------------------------------------------------------------------------
inline void deal_row(const uint8_t* src, int w, uint8_t* odd, uint8_t* even) {
  for (; w >= 64; w -= 64, src += 256, odd += 128, even += 128) {
    const VV d = Q6_W_vdeal_VVR(load(src + 128), load(src), -4);
    store(even, Q6_V_lo_W(d)); store(odd, Q6_V_hi_W(d));
  }
  if (w <= 0) return;
  const VV d = Q6_W_vdeal_VVR(w > 32 ? keep(load(src + 128), 4 * w - 128) : Q6_V_vzero(), keep(load(src), 4 * w), -4);
  store(even, Q6_V_lo_W(d)); store(odd, Q6_V_hi_W(d));
}
inline void undeal_row(const uint8_t* odd, const uint8_t* even, int w, uint8_t* out) {
  for (; w >= 64; w -= 64, odd += 128, even += 128, out += 256) {
    const VV d = Q6_W_vshuff_VVR(load(odd), load(even), -4);
    store(out, Q6_V_lo_W(d)); store(out + 128, Q6_V_hi_W(d));
  }
  if (w <= 0) return;
  const VV d = Q6_W_vshuff_VVR(load(odd), load(even), -4);
  store(out, keep(Q6_V_lo_W(d), 4 * w));
  if (w > 32) store(out + 128, keep(Q6_V_hi_W(d), 4 * w - 128));
}
inline void deal4_row(const uint8_t* src, int w, uint8_t* out, int ps) {
  for (; w > 0; w -= 128, src += 512, out += 128) {
    V v[4];
#pragma unroll
    for (int k = 0; k < 4; k++) v[k] = w >= 128 ? load(src + 128 * k) : w > 32 * k ? keep(load(src + 128 * k), 4 * w - 128 * k) : Q6_V_vzero();
    const VV a = Q6_W_vdeal_VVR(v[1], v[0], -4), b = Q6_W_vdeal_VVR(v[3], v[2], -4);
    const VV even = Q6_W_vdeal_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -4), odd = Q6_W_vdeal_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -4);
    store(out, Q6_V_lo_W(even)); store(out + ps, Q6_V_lo_W(odd));
    store(out + 2 * (ptrdiff_t)ps, Q6_V_hi_W(even)); store(out + 3 * (ptrdiff_t)ps, Q6_V_hi_W(odd));
  }
}
inline void fold_row(const uint8_t* odd, const uint8_t* even, int n, uint8_t* out) {
  const V low = Q6_V_vsplat_R(255);
  V last = load(odd - 128);
  for (int x = 0; x < n; x += 32) {
    const V o = load(odd + 4 * x), e = load(even + 4 * x);
    const V a = Q6_V_vand_VV(Q6_V_vlalign_VVR(o, last, 4), low), b = Q6_V_vand_VV(e, low), c = Q6_V_vand_VV(o, low);
    store(out + 4 * x, Q6_V_vor_VV(a, Q6_V_vor_VV(Q6_Vw_vasl_VwR(b, 8), Q6_Vw_vasl_VwR(c, 16))));
    last = o;
  }
}
inline void state_sums(const Blob& b, const int16_t* const s[3], int n, int32_t* acc, int step) {
  const V half = Q6_V_vsplat_R(1 << (b.sh428 - 1));
  V last[3], cur[3], v[6];           // (one aligned load a row: Clang 18 puts pairs of unaligned ones in an order that differs from build to build)
  for (int dy = 0; dy < 3; dy++) { last[dy] = Q6_V_vzero(); cur[dy] = load(s[dy]); }
  for (int x = 0; x < n; x += 32) {
    for (int dy = 0; dy < 3; dy++) {
      const V next = load(s[dy] + 2 * x + 64);
      v[2 * dy] = Q6_V_vlalign_VVR(cur[dy], last[dy], 2); v[2 * dy + 1] = Q6_V_valign_VVR(next, cur[dy], 2);
      last[dy] = cur[dy]; cur[dy] = next;
    }
    for (int o = 0; o < 8; o++) {
      const int16_t* w = b.w428[o];
      V a = half;                    // (the weights are small enough that no sum of these leaves 32 bits)
      for (int dy = 0; dy < 3; dy++) {
        a = Q6_Vw_vdmpyacc_VwVhRh_sat(a, v[2 * dy], (int32_t)((uint32_t)(uint16_t)w[3 * dy] | (uint32_t)(uint16_t)w[3 * dy + 1] << 16));
        a = Q6_Vw_vdmpyacc_VwVhRh_sat(a, v[2 * dy + 1], (int32_t)(uint32_t)(uint16_t)w[3 * dy + 2]);
      }
      store(acc + o * step + x, keep(Q6_Vw_vasr_VwR(a, b.sh428), 4 * (n - x)));
    }
  }
}

// ---- twice the size ----------------------------------------------------------------------------------------------------------
// The interpolated source row as it is read: vector k and its neighbours, the edge pixels repeated (or zeros with a rim).
struct Ends {
  int s, last; bool rim; Q past;
  Ends(int s_, bool rim_) : s(s_), last((s_ - 1) >> 5), rim(rim_), past(first(4 * ((s_ - 1) & 31) + 4)) {}
  V fix(V t, int k) const {          // the source's last vector: the pixels past it
    if (k != last) return t;
    return Q6_V_vmux_QVV(past, t, rim ? Q6_V_vzero() : Q6_V_vror_VR(t, 124));   // (each pixel's left neighbour: only the first one past the end is read)
  }
  V before(V t0) const { return rim ? Q6_V_vzero() : Q6_V_vror_VR(t0, 4); }      // its last pixel is pixel 0
  V after(V t) const { return rim ? Q6_V_vzero() : Q6_V_vror_VR(t, 124); }       // its first pixel is the source's last (when that ends a vector)
};
inline void any_bytes(const uint8_t* a, const uint8_t* b, int srcps, int v, const UpX& up, int planes, bool rim, uint8_t* out, int ps) {
  const int S = up.S;
  const Ends e(up.s, rim);
  const VV wv = Q6_W_vcombine_VV(Q6_Vb_vsplat_R(v), Q6_Vb_vsplat_R(128 - v));
  if (rim) clear_margins(out, ps, planes);
  for (int g = 0; g < planes; g++) {
    const uint8_t *ra = a + g * srcps, *rb = b + g * srcps;
    uint8_t* d = out + g * ps;
    V cur = e.fix(lerp8(load(ra), load(rb), wv), 0), prev = e.before(cur);
    const V* w = (const V*)up.tab;
    for (int k = 0; 64 * k < S; k++, w += 5) {
      const V next = k < e.last ? e.fix(lerp8(load(ra + 128 * k + 128), load(rb + 128 * k + 128), wv), k + 1) : e.after(cur);
      const V l = Q6_V_vlalign_VVR(cur, prev, 4), r = Q6_V_valign_VVR(next, cur, 4);
      const Q same = Q6_Q_vand_VR(w[4], -1);
      const V ev = lerp8(Q6_V_vmux_QVV(same, cur, l), Q6_V_vmux_QVV(same, r, cur), Q6_W_vcombine_VV(w[1], w[0]));
      const V od = lerp8(cur, r, Q6_W_vcombine_VV(w[3], w[2]));
      const VV o = Q6_W_vshuff_VVR(od, ev, -4);
      const int left = 4 * (S - 64 * k);
      store(d + 256 * k, keep(Q6_V_lo_W(o), left));
      if (left > 128) store(d + 256 * k + 128, keep(Q6_V_hi_W(o), left - 128));
      prev = cur; cur = next;
    }
    if (rim) {                       // the pixels -1 and S: between the source's edge and zero
      const V zero = Q6_V_vzero(), p0 = lerp8(load(ra), load(rb), wv), end = keep(Q6_V_vror_VR(prev, 4 * ((up.s - 1) & 31)), 4);   // (prev: the source's last vector)
      uint8_t* const at = d + 4 * (S & ~31);
      store(d - MARGIN, Q6_V_vor_VV(load(d - MARGIN), lerp8(zero, Q6_V_valign_VVR(p0, zero, 4), Q6_W_vcombine_VV(Q6_Vb_vsplat_R(up.before), Q6_Vb_vsplat_R(128 - up.before)))));
      store(at, Q6_V_vor_VV(load(at), lerp8(zero, Q6_V_vror_VR(end, 128 - 4 * (S & 31)), Q6_W_vcombine_VV(Q6_Vb_vsplat_R(up.after), Q6_Vb_vsplat_R(128 - up.after)))));
    }
  }
}
inline void any_pairs(const uint8_t* a, const uint8_t* b, int v, const UpX& up, int shift, uint8_t* out, int) {
  const int S = up.S;
  const Ends e(up.s, false);
  const V wa = Q6_Vh_vsplat_R(128 - v), wb = Q6_Vh_vsplat_R(v), low = Q6_Vh_vsplat_R(255);
  V cur = e.fix(lerp16(load(a), load(b), wa, wb, 7), 0), prev = e.before(cur);
  const V* w = (const V*)up.tab;
  for (int k = 0; 64 * k < S; k++, w += 5) {
    const V next = k < e.last ? e.fix(lerp16(load(a + 128 * k + 128), load(b + 128 * k + 128), wa, wb, 7), k + 1) : e.after(cur);
    const V l = Q6_V_vlalign_VVR(cur, prev, 4), r = Q6_V_valign_VVR(next, cur, 4);
    const Q same = Q6_Q_vand_VR(w[4], -1);
    const V ev = lerp16(Q6_V_vmux_QVV(same, cur, l), Q6_V_vmux_QVV(same, r, cur), Q6_V_vand_VV(w[0], low), Q6_V_vand_VV(w[1], low), shift);
    const V od = lerp16(cur, r, Q6_V_vand_VV(w[2], low), Q6_V_vand_VV(w[3], low), shift);
    const VV o = Q6_W_vshuff_VVR(od, ev, -4);
    const int left = 4 * (S - 64 * k);
    store(out + 256 * k, keep(Q6_V_lo_W(o), left));
    if (left > 128) store(out + 256 * k + 128, keep(Q6_V_hi_W(o), left - 128));
    prev = cur; cur = next;
  }
}
// The usual case: from exactly half the size. Then the weights along x are a quarter and three quarters everywhere, (a + 3 b + 2) >> 2,
// which two averages give; and with a rim there is nothing special at the ends, as the source's margins are zeros.
inline V quarter(V a, V b) { return Q6_Vub_vavg_VubVub_rnd(Q6_Vub_vavg_VubVub(a, b), b); }
inline VV doubled(V prev, V cur, V next) { return Q6_W_vshuff_VVR(quarter(Q6_V_valign_VVR(next, cur, 4), cur), quarter(Q6_V_vlalign_VVR(cur, prev, 4), cur), -4); }
template <int PLANES, bool RIM>
inline void twice_bytes(const uint8_t* a, const uint8_t* b, int srcps, int v, int s, uint8_t* out, int ps) {
  const V zero = Q6_V_vzero();
  const VV wv = Q6_W_vcombine_VV(Q6_Vb_vsplat_R(v), Q6_Vb_vsplat_R(128 - v));
  const int last = (s - 1) >> 5, left = 8 * s - 256 * last;       // the source's last vector; the bytes that come of it
  V cur[PLANES], prev[PLANES];
#pragma unroll
  for (int g = 0; g < PLANES; g++) {
    cur[g] = lerp8(load(a + g * srcps), load(b + g * srcps), wv);
    prev[g] = RIM ? zero : Q6_V_vror_VR(cur[g], 4);               // (its last pixel is pixel 0)
  }
  V edge = zero;                     // of a margin: the pixel S of the plane before it, the pixel -1 of the one after
  if (RIM) for (int g = 0; g < PLANES; g++) store(out + g * ps - MARGIN, quarter(Q6_V_valign_VVR(cur[g], zero, 4), zero));
  for (int k = last; k > 0; k--) {
    a += 128; b += 128;
#pragma unroll
    for (int g = 0; g < PLANES; g++) {
      const V next = lerp8(load(a + g * srcps), load(b + g * srcps), wv);
      const VV o = doubled(prev[g], cur[g], next);
      store(out + g * ps, Q6_V_lo_W(o)); store(out + g * ps + 128, Q6_V_hi_W(o));
      prev[g] = cur[g]; cur[g] = next;
    }
    out += 256;
  }
  if (RIM) {
    for (int g = 0; g < PLANES; g++) {
      const VV o = doubled(prev[g], cur[g], zero);
      uint8_t* const d = out + g * ps;
      store(d, Q6_V_lo_W(o));
      if (left > 128) { store(d + 128, Q6_V_hi_W(o)); edge = quarter(Q6_V_vlalign_VVR(zero, cur[g], 4), zero); } else edge = Q6_V_hi_W(o);
      uint8_t* const margin = d + (left > 128 ? 256 : 128);
      store(margin, g + 1 < PLANES ? Q6_V_vor_VV(edge, load(margin)) : edge);
    }
    return;
  }
  const Q past = first(left >> 1), lo = first(left < 128 ? left : 128), hi = first(left > 128 ? left - 128 : 128);
#pragma unroll
  for (int g = 0; g < PLANES; g++) {
    const V again = Q6_V_vror_VR(cur[g], 124);                    // (each pixel's left neighbour: only the first one past the end is read)
    const VV o = doubled(prev[g], Q6_V_vmux_QVV(past, cur[g], again), again);
    store(out + g * ps, Q6_V_vmux_QVV(lo, Q6_V_lo_W(o), zero));
    if (left > 128) store(out + g * ps + 128, Q6_V_vmux_QVV(hi, Q6_V_hi_W(o), zero));
  }
}
inline void up_bytes(const uint8_t* a, const uint8_t* b, int srcps, int v, const UpX& up, int planes, bool rim, uint8_t* out, int ps) {
  if (up.S != 2 * up.s) any_bytes(a, b, srcps, v, up, planes, rim, out, ps);
  else if (rim) twice_bytes<2, true>(a, b, srcps, v, up.s, out, ps);
  else if (planes == 4) twice_bytes<4, false>(a, b, srcps, v, up.s, out, ps);
  else twice_bytes<2, false>(a, b, srcps, v, up.s, out, ps);
}
// 16-bit pairs. Twice the value (shift 6) is (a + 3 b + 1) >> 1 = b + ((a + b + 1) >> 1).
template <int SHIFT>
inline VV doubled16(V prev, V cur, V next) {
  const V l = Q6_V_vlalign_VVR(cur, prev, 4), r = Q6_V_valign_VVR(next, cur, 4);
  if (SHIFT == 6) return Q6_W_vshuff_VVR(Q6_Vh_vadd_VhVh_sat(cur, Q6_Vh_vavg_VhVh_rnd(r, cur)), Q6_Vh_vadd_VhVh_sat(cur, Q6_Vh_vavg_VhVh_rnd(l, cur)), -4);
  return Q6_W_vshuff_VVR(Q6_Vh_vavg_VhVh_rnd(Q6_Vh_vavg_VhVh(r, cur), cur), Q6_Vh_vavg_VhVh_rnd(Q6_Vh_vavg_VhVh(l, cur), cur), -4);
}
template <int SHIFT>
inline void twice_pairs(const uint8_t* a, const uint8_t* b, int v, int s, uint8_t* out) {
  const V wa = Q6_Vh_vsplat_R(128 - v), wb = Q6_Vh_vsplat_R(v), zero = Q6_V_vzero();
  const int last = (s - 1) >> 5, left = 8 * s - 256 * last;
  V cur = lerp16(load(a), load(b), wa, wb, 7), prev = Q6_V_vror_VR(cur, 4);
  for (int k = last; k > 0; k--, out += 256) {
    a += 128; b += 128;
    const V next = lerp16(load(a), load(b), wa, wb, 7);
    const VV o = doubled16<SHIFT>(prev, cur, next);
    store(out, Q6_V_lo_W(o)); store(out + 128, Q6_V_hi_W(o));
    prev = cur; cur = next;
  }
  const V again = Q6_V_vror_VR(cur, 124);
  const VV o = doubled16<SHIFT>(prev, Q6_V_vmux_QVV(first(left >> 1), cur, again), again);
  store(out, Q6_V_vmux_QVV(first(left < 128 ? left : 128), Q6_V_lo_W(o), zero));
  if (left > 128) store(out + 128, Q6_V_vmux_QVV(first(left - 128), Q6_V_hi_W(o), zero));
}
inline void up_pairs(const uint8_t* a, const uint8_t* b, int v, const UpX& up, int shift, uint8_t* out, int ps) {
  if (up.S != 2 * up.s) any_pairs(a, b, v, up, shift, out, ps);
  else if (shift == 6) twice_pairs<6>(a, b, v, up.s, out);
  else twice_pairs<7>(a, b, v, up.s, out);
}
inline void scale_pairs(uint8_t* row, int W, int k) {
  const int kk = (k & 0xFFFF) * 0x10001;
  for (int x = 0; x < 4 * W; x += 128) store(row + x, Q6_Vh_vmpy_VhRh_s1_rnd_sat(load(row + x), kk));
}

// ---- matching ----------------------------------------------------------------------------------------------------------------
// The weighted sums of the sums of absolute differences (sad: nsad vectors and one of zeros after an odd number).
inline void weigh(const Matcher& m, const V* sad, uint8_t* out, int ps, int left) {
  V h[MAX_PAIRS];
  const int n = m.npair;
  for (int k = 0; k < n; k++) h[k] = Q6_Vh_vshuffe_VhVh(sad[2 * k + 1], sad[2 * k]);
  for (int o = 0; o < m.cout; o += 4) {
    V a[4];
    for (int j = 0; j < 4; j++) {
      a[j] = Q6_V_vsplat_R(m.bias[o + j]);
      for (int k = 0; k < n && o + j < m.cout; k++) a[j] = Q6_Vw_vdmpyacc_VwVhRb(a[j], h[k], m.w[k * m.cout + o + j]);
    }
    store(out + (o / 4) * ps, keep(to_bytes(a, scale_of(m, o, m.cout)), left));
  }
}

// What the fetching needs to know of 32 pixels of one search. A step is a pixel's motion in whole pixels. Neighbours mostly have
// nearly the same one: then their patches come out of one window of the image, a little larger than a patch, by plain loads.
// Where they do not, as at the edge of something that moves, gathers fetch them: those can do it all, but take longer.
struct Spot {                          // (block::locate_2 writes it)
  V w[4];                              // 128 - u, u, 128 - v, v in every byte: the fractions
  V step;                              // 16-bit pairs: x, y
};
constexpr int NEAR_X = 3, NEAR_Y = 1;   // how much larger a window can be than a patch
struct Box {                           // from two words: the smallest step in x and y, the largest one's complement
  int x0, y0, dx, dy;
  explicit Box(const int32_t* box) {
    const int32_t lo = box[0], hi = ~box[1];
    x0 = (int16_t)lo; y0 = lo >> 16; dx = (int16_t)hi - x0; dy = (hi >> 16) - y0;
  }
  bool near() const { return dx <= NEAR_X && dy <= NEAR_Y; }
  int corner() const { return (x0 & 0xFFFF) | (int32_t)((uint32_t)y0 << 16); }
};
inline V lanes() {                   // 0, 1, 2, ... in the low half of every word
  static const int32_t n[32] __attribute__((aligned(128))) = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
  return load(n);
}
inline Q bit(V words, int k) { return Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), Q6_Vw_vasl_VwR(words, 31 - k)); }
// Box's two words over the pixels in `in`, again and again: the smallest steps gather in the even words, the complements in the odd ones.
inline V box_of(V step, Q in, V lane) {
  const V none = Q6_Vh_vsplat_R(0x7FFF), lo = Q6_V_vmux_QVV(in, step, none), hi = Q6_V_vmux_QVV(in, Q6_V_vnot_V(step), none), by4 = Q6_Vb_vsplat_R(4);
  V t = Q6_V_vmux_QVV(bit(lane, 0), Q6_Vh_vmin_VhVh(hi, Q6_V_vdelta_VV(hi, by4)), Q6_Vh_vmin_VhVh(lo, Q6_V_vdelta_VV(lo, by4)));
#pragma unroll
  for (int k = 8; k < 128; k <<= 1) t = Q6_Vh_vmin_VhVh(t, Q6_V_vdelta_VV(t, Q6_Vb_vsplat_R(k)));   // with the neighbour of k bytes
  return t;
}
// Places count from the first corner that can be read: a patch's side, P = 2 r + 2 pixels, left of the image and above it.
inline int own_place(int x, int y, int r) { return ((x + r + 2) & 0xFFFF) | (int32_t)((uint32_t)(y + r + 2) << 16); }
inline int last_corner(const Img& m, int r) { return ((m.w + 2 * r + 2) & 0xFFFF) | (int32_t)((uint32_t)(m.h + 2 * r + 2) << 16); }
// Positions of pixels x .. x + 31 of row y. r: the search's radius; left: bytes of them inside the image; box: Box's words.
inline void locate(const uint8_t* flow, int x, int y, const Img& m, int r, int left, V lane, Spot* s, V* box) {
  const V f = flow ? load(flow + 4 * x) : Q6_V_vzero(), p = Q6_Vh_vavg_VhVh_rnd(f, Q6_V_vzero());
  const V frac = Q6_V_vand_VV(p, Q6_Vh_vsplat_R(127)), b = Q6_Vb_vshuffe_VbVb(frac, frac);
  const V u = Q6_Vh_vshuffe_VhVh(b, b), v = Q6_Vh_vshuffo_VhVh(b, b), one28 = Q6_Vb_vsplat_R(128);
  s->w[0] = Q6_Vb_vsub_VbVb(one28, u); s->w[1] = u; s->w[2] = Q6_Vb_vsub_VbVb(one28, v); s->w[3] = v;
  // the corner, from the first one that can be read, (-P, -P), to the last one
  const V own = Q6_Vh_vadd_VhVh(lane, Q6_V_vsplat_R(own_place(x, y, r)));
  V c = Q6_Vh_vadd_VhVh_sat(own, Q6_Vh_vasr_VhR(p, 7));
  c = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(c, Q6_V_vzero()), Q6_V_vsplat_R(last_corner(m, r)));
  s->step = Q6_Vh_vsub_VhVh(c, own);
  *box = box_of(s->step, first(left), lane);
}

// 32 neighbours lie in one line of the memory, and a gather fetches one after another what lies in one line. It takes a quarter of the time
// if they lie in four lines (14 cycles against 56 with four threads at it, measured, V73). So one gather takes all four planes: gather g
// plane g ^ (k & 3) for pixel k. The fixed image's planes are mixed in the same way, and the sums over all planes stay what they are.
inline const uint8_t* first_corner(const Img& m, int P) { return m.p - (ptrdiff_t)P * m.rs - 4 * P; }
inline int reach(const Img& m, int P) { return (m.h + 2 * P) * m.rs + 4 * (m.w + 2 * P) - 1; }
#ifndef L4_ASM
// The patches of 32 pixels: to[g][j * P + i] = pixels (corner + (i, j)); f: the fixed image, its planes to mixed.
template <int P>
inline void gather(V step, const Img& m, int own, V lane, V* to, const uint8_t* f, int fps, V* mixed) {
  const uint8_t* const origin = first_corner(m, P);
  const int rs = m.rs, most = reach(m, P);
  const Q odd = bit(lane, 0), two = bit(lane, 1);
  const V three = Q6_V_vand_VV(lane, Q6_V_vsplat_R(3));
  const V at = Q6_Vw_vdmpy_VhRh_sat(Q6_Vh_vadd_VhVh(step, Q6_Vh_vadd_VhVh(lane, Q6_V_vsplat_R(own))), 4 | (int32_t)((uint32_t)rs << 16));
  for (int g = 0; g < 4; g++, to += P * P) {
    const V a = Q6_Vw_vdmpyacc_VwVhRh_sat(at, Q6_V_vxor_VV(three, Q6_V_vsplat_R(g)), m.ps);
    for (int j = 0; j < P; j++) for (int i = 0; i < P; i++) Q6_vgather_ARMVw(to + j * P + i, L4_BASE(origin + (ptrdiff_t)j * rs + 4 * i), most, a);
    auto plane = [&](int k) { return load(f + (g ^ k) * fps); };
    mixed[g] = Q6_V_vmux_QVV(two, Q6_V_vmux_QVV(odd, plane(3), plane(2)), Q6_V_vmux_QVV(odd, plane(1), plane(0)));
  }
}
#endif
inline const uint8_t* window(const Box& b, const Img& m, int x, int y, int r) { return m.p + (ptrdiff_t)(y - r + b.y0) * m.rs + 4 * (x - r + b.x0); }
#ifndef L4_ASM
// The patches of 32 pixels out of one window: to[g][j * P + i] = pixels (corner + (i, j)) of plane g.
template <int P>
inline void take(const uint8_t* from, const Box& b, V step, const Img& m, V* to) {
  const V zero = Q6_V_vzero(), more = Q6_Vh_vsub_VhVh(step, Q6_V_vsplat_R(b.corner()));
  const Q one = bit(more, 0), two = bit(more, 1), down = bit(more, 16);
  for (int g = 0; g < 4; g++, from += m.ps, to += P * P) {
    V above[P];
    for (int j = 0; j < P + b.dy; j++) {
      const uint8_t* const q = from + (ptrdiff_t)j * m.rs;
      V c[P + NEAR_X];
      for (int i = 0; i < P + b.dx; i++) c[i] = loadu(q + 4 * i);
      if (b.dx > 1) for (int i = 0; i <= P; i++) c[i] = Q6_V_vmux_QVV(two, i + 2 < P + b.dx ? c[i + 2] : zero, c[i]);
      for (int i = 0; i < P; i++) {
        const V v = b.dx ? Q6_V_vmux_QVV(one, c[i + 1], c[i]) : c[i];
        if (j >= b.dy) to[(j - b.dy) * P + i] = b.dy ? Q6_V_vmux_QVV(down, v, above[i]) : v;
        above[i] = v;
      }
    }
  }
}
#endif
// The sums of absolute differences of one search: q the patches, f the fixed image's 32 pixels (plane by plane, ps apart).
template <int N>
inline void differences(const V* q, const uint8_t* f, int ps, const V* w, V* sad) {
  constexpr int P = N + 1;
  const VV wx = Q6_W_vcombine_VV(w[1], w[0]), wy = Q6_W_vcombine_VV(w[3], w[2]);
  for (int g = 0; g < 4; g++, q += P * P, f += ps) {
    const V fx = load(f);
    V above[N];
    for (int i = 0; i < N; i++) above[i] = lerp8(q[i], q[i + 1], wx);
    for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) {
      const V h = lerp8(q[(j + 1) * P + i], q[(j + 1) * P + i + 1], wx);
      const V d = Q6_Vub_vabsdiff_VubVub(lerp8(above[i], h, wy), fx);
      sad[j * N + i] = g ? Q6_Vuw_vrmpyacc_VuwVubRub(sad[j * N + i], d, 0x01010101) : Q6_Vuw_vrmpy_VubRub(d, 0x01010101);
      above[i] = h;
    }
  }
}
#ifdef L4_ASM
struct Mix {                           // what block::apart_1 and _2 need of these planes, the same for a whole row
  V fixed[4];                          // (theirs: the fixed image's planes, mixed)
  V lane;
  V to[4];                             // from plane 0 to a pixel's plane in gather g, bytes
  V odd, two;                          // k & 1, k & 2: below zero
};
inline void make_mix(Mix& x, V lane, int ps) {
  x.lane = lane; x.odd = Q6_Vw_vasl_VwR(lane, 31); x.two = Q6_Vw_vasl_VwR(lane, 30);
  for (int g = 0; g < 4; g++) x.to[g] = Q6_Vw_vdmpy_VhRh_sat(Q6_V_vxor_VV(Q6_V_vand_VV(lane, Q6_V_vsplat_R(3)), Q6_V_vsplat_R(g)), ps);
}
// The sums of absolute differences of 32 pixels whose patches come out of one window, as large as d says: x | y << 2 pixels more than a patch
// (R = 2: or larger, for less code).
template <int R>
inline void near(int d, const uint8_t* from, int ps, int rs, const V* w, const uint8_t* f, int fps, V* to, int corner) {
  using namespace block;
  if (R == 2) {
    if (d & 2) near_2_31(from, ps, rs, w, f, fps, to, corner);
    else if (d & 4) near_2_11(from, ps, rs, w, f, fps, to, corner);
    else near_2_10(from, ps, rs, w, f, fps, to, corner);
    return;
  }
  switch (d) {
    case 0: return near_1_00(from, ps, rs, w, f, fps, to, corner);
    case 1: return near_1_10(from, ps, rs, w, f, fps, to, corner);
    case 2: case 3: return near_1_30(from, ps, rs, w, f, fps, to, corner);
    case 4: return near_1_01(from, ps, rs, w, f, fps, to, corner);
    case 5: return near_1_11(from, ps, rs, w, f, fps, to, corner);
    default: return near_1_31(from, ps, rs, w, f, fps, to, corner);
  }
}
template <int R, bool ONE>             // ONE: one search only. (Two are a loop: unrolled, its many addresses went over the stack.)
inline void match_t(const Matcher& m, const Img& moved, const Img& fixed, const uint8_t* const flow[2], int y, uint8_t* out, int ps, void* scratch) {
  constexpr int P = 2 * R + 2, SET = 4 * P * P;
  V* const set = (V*)scratch;                                     // one search's patches, when they are gathered
  V* const sums = set + SET;                                      // (R = 2: the 100 differences, weigh_25_16 adds them)
  V* const lane = sums + 100;                                     // and two vectors of zeros, for a search without motion
  Mix* const mix = (Mix*)(lane + 3);
  Spot* const spots = (Spot*)(mix + 1);                           // [4][searches]
  static_assert((SET + 114) * 128 + 8 * sizeof(Spot) <= 52 * 1024 && sizeof(Mix) == 11 * 128, "match_row's scratch");
  int32_t boxes[2][2][32] __attribute__((aligned(128)));          // [][search]. Not in the VTCM: a scalar read there takes 45 cycles
  const int W = fixed.w, S = ONE ? 1 : m.nsearch, corner = last_corner(moved, R), mps = moved.ps, rs = moved.rs, fps = fixed.ps;
  const uint8_t* const wide = m.wide;
  lane[0] = lanes(); lane[1] = lane[2] = Q6_V_vzero();
  bool gathered = false;
  auto look = [&](int x, int at) {                                // two blocks; the second one may lie past the row's end
    const int left = 4 * (W - x), own = own_place(x, y, R), own1 = own_place(x + 32, y, R);
    for (int s = 0; x < W && s < S; s++) {
      block::locate_2(flow[s] ? flow[s] + 4 * x : (const uint8_t*)(lane + 1), &spots[2 * (2 * at + s)], boxes[at][s], lane, own, own1, corner,
                      Q6_R_min_RR(left, 128), Q6_R_max_RR(Q6_R_min_RR(left - 128, 128), 4));
      Q6_dcfetch_A(boxes[at][s]);
    }
  };
  look(0, 0); look(64, 1);
  const uint8_t *from = moved.p + (ptrdiff_t)(y - R) * rs - 4 * R, *f = row(fixed, y);   // from: the first pixel's window, without motion
  for (int x = 0, at = 0; x < W; x += 64, at ^= 1, from += 256, f += 256, out += 256) {
    if (x) look(x + 64, at ^ 1);                                  // (early, as boxes are read as scalars)
    const int blocks = W - x > 32 ? 2 : 1;
    V* to = sums;
    for (int s = 0; s < S; s++) {
      const V* w = spots[2 * (2 * at + s)].w;
      const int32_t* box = boxes[at][s];
      for (int k = 0; k < 128 * blocks; k += 128, w += sizeof(Spot) / 128, box += 2, to += 9) {
        const int32_t least = box[0], more = Q6_R_vsubh_RR(~box[1], least);   // 16-bit pairs x, y: the smallest step, what the largest one has more
        if (!(more & ~(NEAR_X | NEAR_Y << 16)))
          near<R>((more | more >> 14) & 7, from + k + 4 * (int16_t)least + (ptrdiff_t)(least >> 16) * rs, mps, rs, w, f + k, fps, to, least);
        else {
          if (!gathered) { make_mix(*mix, lane[0], mps); gathered = true; }
          (R == 2 ? block::apart_2 : block::apart_1)(first_corner(moved, P), rs, set, set, w, f + k, fps, to, &mix->lane, own_place(x + k / 4, y, R), reach(moved, P));
        }
        if (R == 2) { block::weigh_25_16(sums, m.two, wide, out + k, ps); to = sums - 9; }
      }
    }
    if (R == 2) continue;
    if (S == 2) (blocks == 2 ? block::weigh_18_8_2 : block::weigh_18_8)(sums, m.w, wide, out, ps);
    else for (int k = 0; k < blocks; k++) {
      if (m.plain) block::weigh_plain(sums + 9 * k, m.K, wide, out + 128 * k, ps);
      else block::weigh_9_9(sums + 9 * k, m.w, wide, out + 128 * k, ps);
    }
  }
  const int last = (W - 1) & 63;                                  // the last pixel's place in its two blocks
  keep_planes(out - 256 + 128 * (last >> 5), ps, (m.cout + 3) / 4, 4 * (last & 31) + 4);
}
#else
template <int R, int S>
inline void match_t(const Matcher& m, const Img& moved, const Img& fixed, const uint8_t* const flow[2], int y, uint8_t* out, int ps, void* scratch) {
  constexpr int N = 2 * R + 1, P = N + 1, SET = 4 * P * P;
  V* const set = (V*)scratch;                                     // one search's patches
  V* const sad = set + SET;
  V* const mixed = sad + N * N * S + 1;
  Spot& p = *(Spot*)(mixed + 4);
  V box;
  const int W = fixed.w, n = (W + 31) >> 5;
  const V lane = lanes();
  sad[N * N * S] = Q6_V_vzero();
  const uint8_t* const f = row(fixed, y);
  for (int k = 0; k < n; k++) {
    const int left = 4 * (W - 32 * k);
    for (int s = 0; s < S; s++) {
      locate(flow[s], 32 * k, y, moved, R, left, lane, &p, &box);
      const Box b((const int32_t*)&box);
      const bool near = b.near();
      if (near) take<P>(window(b, moved, 32 * k, y, R), b, p.step, moved, set);
      else gather<P>(p.step, moved, own_place(32 * k, y, R), lane, set, f + 128 * k, fixed.ps, mixed);
      differences<N>(set, near ? f + 128 * k : (const uint8_t*)mixed, near ? fixed.ps : 128, p.w, sad + s * N * N);
    }
    weigh(m, sad, out + 128 * k, ps, left);
  }
}
#endif
inline void match_row(const Matcher& m, const Img& moved, const Img& fixed, const uint8_t* const flow[2], int y, uint8_t* out, int ps, void* scratch) {
#ifdef L4_ASM
  (m.r == 2 ? match_t<2, true> : m.nsearch == 1 ? match_t<1, true> : match_t<1, false>)(m, moved, fixed, flow, y, out, ps, scratch);
#else
  if (m.r == 2) match_t<2, 1>(m, moved, fixed, flow, y, out, ps, scratch);
  else if (m.nsearch == 1) match_t<1, 1>(m, moved, fixed, flow, y, out, ps, scratch);
  else match_t<1, 2>(m, moved, fixed, flow, y, out, ps, scratch);
#endif
}
inline void still_row(const Matcher& m, const uint8_t* const before[3], const uint8_t* now, int srcps, int planes, int W, uint8_t* out, int ps) {
#ifdef L4_ASM
  int x = 0;
  for (; x < 4 * W; x += 128) block::still_427(before[0] + x, before[1] + x, before[2] + x, now + x, srcps, m.w, m.wide, out + x, ps);
  keep_planes(out + x - 128, ps, 2, 4 * W - x + 128);
  return;
#endif
  for (int x = 0; x < W; x += 32) {
    V sad[10];
    sad[9] = Q6_V_vzero();
    for (int k = 0; k < 9; k++)
      for (int g = 0; g < planes; g++) {
        const V d = Q6_Vub_vabsdiff_VubVub(loadu(before[k / 3] + g * srcps + 4 * (x + k % 3 - 1)), load(now + g * srcps + 4 * x));
        sad[k] = g ? Q6_Vuw_vrmpyacc_VuwVubRub(sad[k], d, 0x01010101) : Q6_Vuw_vrmpy_VubRub(d, 0x01010101);
      }
    weigh(m, sad, out + 4 * x, ps, 4 * (W - x));
  }
}
inline void warp_row(const Img& c, const uint8_t* flow, int y, int16_t* out, void* scratch) {
  V* const q = (V*)scratch;          // four corners of two blocks of 32 pixels
  const uint8_t* const origin = c.p - 2 * (ptrdiff_t)c.rs - 8;
  const int region = (c.h + 4) * c.rs + 4 * (c.w + 4);
  const V lane = lanes(), low = Q6_Vh_vsplat_R(127), one28 = Q6_Vh_vsplat_R(128);
  for (int x = 0; x < c.w; x += 64) {
    V r[2];
    V p[2];
    for (int k = 0; k < 2; k++) {
      p[k] = Q6_Vh_vavg_VhVh_rnd(x + 32 * k < c.w ? load(flow + 4 * (x + 32 * k)) : Q6_V_vzero(), Q6_V_vzero());
      V at = Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh(lane, Q6_V_vsplat_R(((x + 32 * k + 2) & 0xFFFF) | (int32_t)((uint32_t)(y + 2) << 16))), Q6_Vh_vasr_VhR(p[k], 7));
      at = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(at, Q6_V_vzero()), Q6_V_vsplat_R(((c.w + 2) & 0xFFFF) | (int32_t)((uint32_t)(c.h + 2) << 16)));
      const V off = Q6_Vw_vdmpy_VhRh_sat(at, 4 | (int32_t)((uint32_t)c.rs << 16));
      Q6_vgather_ARMVw(q + 4 * k, L4_BASE(origin), region - 1, off); Q6_vgather_ARMVw(q + 4 * k + 1, L4_BASE(origin + 4), region - 1, off);
      Q6_vgather_ARMVw(q + 4 * k + 2, L4_BASE(origin + c.rs), region - 1, off); Q6_vgather_ARMVw(q + 4 * k + 3, L4_BASE(origin + c.rs + 4), region - 1, off);
    }
    for (int k = 0; k < 2; k++) {    // both halves are interpolated; the second value is kept
      const V f = Q6_V_vand_VV(p[k], low), u = Q6_Vh_vshuffe_VhVh(f, f), v = Q6_Vh_vshuffo_VhVh(f, f), nu = Q6_Vh_vsub_VhVh(one28, u), nv = Q6_Vh_vsub_VhVh(one28, v);
      r[k] = lerp16(lerp16(q[4 * k], q[4 * k + 1], nu, u, 7), lerp16(q[4 * k + 2], q[4 * k + 3], nu, u, 7), nv, v, 7);
    }
    store(out + x, Q6_Vh_vpacko_VwVw(r[1], r[0]));
  }
}

// ---- what the app gets -------------------------------------------------------------------------------------------------------
inline void mask_row(const uint8_t* table, const uint8_t* state, int W, int16_t* packed, uint8_t* out) {
  const V lo = Q6_Vb_vshuff_Vb(load(table)), hi = Q6_Vb_vshuff_Vb(load(table + 128)), zero = Q6_V_vzero();
  for (int x = 0; x < W; x += 128) {
    V h[2];
    for (int k = 0; k < 2; k++) {
      const uint8_t* s = state + 4 * x + 256 * k;
      const int left = W - x - 64 * k;
      h[k] = left > 0 ? Q6_Vh_vpacke_VwVw(left > 32 ? load(s + 128) : zero, load(s)) : zero;
      h[k] = left > 0 ? keep(h[k], 2 * left) : h[k];
      if (left > 0) store(packed + x + 64 * k, h[k]);
    }
    const V i = Q6_Vub_vasr_VhVhR_rnd_sat(Q6_Vh_vabs_Vh_sat(h[1]), Q6_Vh_vabs_Vh_sat(h[0]), 3);   // pixels k, 64 + k side by side
    V t = Q6_Vb_vlut32_VbVbR(i, lo, 0);
    t = Q6_Vb_vlut32or_VbVbVbR(t, i, lo, 1); t = Q6_Vb_vlut32or_VbVbVbR(t, i, lo, 2); t = Q6_Vb_vlut32or_VbVbVbR(t, i, lo, 3);
    t = Q6_Vb_vlut32or_VbVbVbR(t, i, hi, 4); t = Q6_Vb_vlut32or_VbVbVbR(t, i, hi, 5); t = Q6_Vb_vlut32or_VbVbVbR(t, i, hi, 6); t = Q6_Vb_vlut32or_VbVbVbR(t, i, hi, 7);
    const V minus = Q6_Vb_vshuffe_VbVb(Q6_Vh_vasr_VhR(h[1], 15), Q6_Vh_vasr_VhR(h[0], 15));       // all ones where the state is below zero
    store(out + x, Q6_Vb_vdeal_Vb(Q6_V_vxor_VV(t, minus)));                                      // 255 - t = ~t
  }
}
// 64 values / 64 as IEEE halves, to the nearest even (as code_to_half, tf_flow.cpp): the leading one is moved to bit 15, and rounding
// away the lowest 5 bits is an average with 15, or with 16 if bit 5 is odd. A mantissa that rounds up to 2048 carries into the exponent.
inline V halves(V d) {
  const V a = Q6_Vh_vabs_Vh(d), n = Q6_Vuh_vcl0_Vuh(a), m = Q6_Vh_vasl_VhVh(a, n);
  const V odd = Q6_Vuh_vmpy_VuhVuh_rs16(Q6_V_vand_VV(m, Q6_Vh_vsplat_R(32)), Q6_Vh_vsplat_R(2048));   // bit 5
  const V r = Q6_Vuh_vlsr_VuhR(Q6_Vuh_vavg_VuhVuh(m, Q6_Vh_vadd_VhVh(odd, Q6_Vh_vsplat_R(15))), 4);
  const V h = Q6_Vh_vmpyiacc_VhVhVh(Q6_Vh_vadd_VhVh(r, Q6_Vh_vsplat_R(23 * 1024)), n, Q6_Vh_vsplat_R(-1024));
  return Q6_V_vor_VV(Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(a, Q6_V_vzero()), Q6_V_vzero(), h), Q6_V_vand_VV(d, Q6_Vh_vsplat_R((int16_t)0x8000)));
}
inline void half_row(const int16_t* s, int n, uint16_t* out) { for (int i = 0; i < n; i += 64) store(out + i, halves(load(s + i))); }
inline void halves_row(const int16_t* s, int n, uint16_t* first_, uint16_t* second) {
  for (int i = 0; i < n; i += 64) {
    const V a = halves(load(s + 2 * i)), b = n - i > 32 ? halves(load(s + 2 * i + 64)) : Q6_V_vzero();
    store(first_ + i, Q6_Vh_vpacke_VwVw(b, a)); store(second + i, Q6_Vh_vpacko_VwVw(b, a));
  }
}

}  // namespace hvx
}  // namespace l4
