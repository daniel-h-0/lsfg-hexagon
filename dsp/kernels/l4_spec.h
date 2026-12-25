// SPDX-License-Identifier: GPL-3.0-or-later
// LSFG 4's analysis in whole numbers: the parameters, the image layout, and every kernel in plain C++ (namespace l4::ref).
// This file is the definition. The vector kernels (l4_hvx.h) give the same bytes, and tests/test_l4.cpp runs this version.
//
// What LSFG 4 computes once per game frame, on a pyramid of the frame (level i is 1 / 2^i of the flow size). The numbers are
// the shaders' resource ids; the sizes are ceilings, S(k) = ceil(flow size / 2^k):
//   features  416 (stride 2) 417 418          8 channels at S(i + 1); level 0's are kept for the menu detection
//             419 (stride 2) 420 421         16 channels at S(i + 2), kept for the next frame
//   menus     427 (match) 428 (stride 2) 429 430 431    a mask and its state at S(1), from level 0's 8-channel features
//   flow A    405 (match) 406 (stride 2) 407 408 409, enlarged, 410    both directions, every level, at S(i + 2)
//   flow B    411 (match) 412 (stride 2) 413 414, enlarged, 415        both directions, levels 0 to 2
//   blend C   422 (match) 423 (stride 2) 424 425, enlarged, 426        both directions, every level
//   403       C's second value read where flow B points, at S(2)
// The app's GPU makes the pyramid (401, 402) and the generated frames (404).
//
// Values. Features are bytes, value = code / 255. Flow and blend values are 16-bit, 64 steps to one; the menu state has 256.
// Positions are in 1/128 of a pixel. Weights are 8-bit; sums are 32-bit; a sum becomes a code as
//   hi = (sum * M) >> 32;  v = sat16((hi + 2^(R - 1)) >> R);  bytes: clamp(v, 0, 255)
//
// Layout. A row of an image with C channels is ceil(C / 4) planes, each pixel one 32-bit word (byte j = channel 4 g + j; flow
// and blend: two 16-bit halves). A plane row starts with MARGIN zero bytes, and is zero from the last pixel to its end: the next
// plane's margin is also this one's right margin. The images that matching reads have MROWS zero rows above and below.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace l4 {

// ---- parameters ("TFL4", made by the host's lsfg_npu_params_l4.c from the user's own Lossless.dll) -------------------------
struct ConvParams {                  // as fc::ConvParams (conv_hvx.h)
  int32_t cin, cout, R, pre, out16, offset, u16in, reserved;
  int32_t w[16 * 9 * 4];             // [o][tap = 3 dy + dx][g]: 4 signed bytes, byte j = weight of input channel 4 g + j
  int32_t bias[16], M[16];
};
static_assert(sizeof(ConvParams) == 2464, "ConvParams layout");
struct MatchParams {
  int32_t r, nsearch, cout, R;       // offsets -r..r both ways, for each of nsearch flows
  int8_t w[16][2][26];               // [o][search][offset, row by row]
  int32_t bias[16], M[16];
};
static_assert(sizeof(MatchParams) == 976, "MatchParams layout");
enum { M427, M405, M411, M422, NMATCH };
enum { C416, C417, C418, C419, C420, C421, C428, C429, C430, C431, C406, C407, C408, C409, C410, C412, C413, C414, C415,
       C423, C424, C425, C426, NCONV };
// Each pass's shape: planes of 4 channels read (the ninth channel of 406 apart), stride 2 or not, outputs.
struct Shape { uint8_t planes, s2, cout; };
constexpr Shape CONV_SHAPE[NCONV] = {{1, 1, 8}, {2, 0, 8}, {2, 0, 8}, {2, 1, 16}, {4, 0, 16}, {4, 0, 16}, {2, 1, 8}, {2, 0, 8}, {2, 0, 8}, {2, 0, 1},
  {2, 1, 16}, {4, 0, 16}, {4, 0, 16}, {4, 0, 16}, {4, 0, 2}, {4, 1, 16}, {4, 0, 16}, {4, 0, 16}, {4, 0, 2}, {2, 1, 8}, {2, 0, 8}, {2, 0, 8}, {2, 0, 2}};
struct Search { uint8_t r, nsearch, cout; };
constexpr Search MATCH_SHAPE[NMATCH] = {{1, 1, 8}, {1, 1, 9}, {2, 1, 16}, {1, 2, 8}};
struct Blob {
  char magic[4];                     // "TFL4"
  int32_t version, bytes, k426;      // 1; sizeof(Blob); 426's gain on the coarser values, 32768 to one
  int32_t sh428, reserved[3];        // 428's sum gets (sum of state x w428 + 2^(sh428 - 1)) >> sh428
  int16_t w428[8][10];               // [o][tap], the last one 0
  int8_t w420[16][8];                // [o][channel]: 420's weights on the features at twice the size
  MatchParams match[NMATCH];
  ConvParams conv[NCONV];
};
static_assert(sizeof(Blob) == 32 + 160 + 128 + 4 * 976 + 23 * 2464, "Blob layout");

// ---- small arithmetic ------------------------------------------------------------------------------------------------------
inline int sat16(int64_t v) { return v > 32767 ? 32767 : v < -32768 ? -32768 : (int)v; }
inline int satu8(int v) { return v > 255 ? 255 : v < 0 ? 0 : v; }
inline int requant(int32_t acc, int32_t M, int R) {
  const int64_t hi = ((int64_t)acc * M) >> 32;
  return sat16((hi + ((int64_t)1 << (R - 1))) >> R);
}
inline int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

// ---- what the kernels take --------------------------------------------------------------------------------------------------
// A layer as the kernels take it: for each tap one 4-byte word of weights an output, the taps in this order:
//   for each input row (dy = -1, 0, 1), for each plane: the pixels x - 1, x, x + 1 (stride 2: 2 x - 1, 2 x, 2 x + 1);
//   then the folded channel's three rows (406: word = channel 8 at 2 x - 1, 2 x, 2 x + 1, 0); then 420's two planes.
constexpr int MAX_TAPS = 40;
enum Form : uint8_t { P1S_8, P2_8, P2S_8, P2S_16, P2S1_16, P4_16, P4X_16, P4S_16, P4_2, P2_2, P2_1 };   // planes, S: stride 2, 1: the fold, X: extra; outputs
struct Layer {
  int ntap, planes, s2, fold, extra, cout, R;
  Form form;
  alignas(8) int32_t w[16 * MAX_TAPS];   // [tap * cout + o]
  int32_t bias[16], M[16];
  const uint8_t* wide;                   // the vector kernels': for each output a vector of its bias and one of its M
};
constexpr int WIDE = 16 * 2 * 128;       // the bytes of such a table, 128-byte aligned
inline const uint8_t* make_wide(uint8_t* mem, const int32_t* bias, const int32_t* M, int cout) {
  int32_t* v = (int32_t*)mem;
  for (int o = 0; o < cout; o++, v += 64) for (int i = 0; i < 32; i++) { v[i] = bias[o]; v[32 + i] = M[o]; }
  return mem;
}
inline const uint8_t* make_wide(uint8_t* mem, const Layer& l) { return make_wide(mem, l.bias, l.M, l.cout); }
inline void make_layer(Layer& l, const Blob& b, int k) {
  const ConvParams& c = b.conv[k];
  const int planes = CONV_SHAPE[k].planes;
  const bool s2 = CONV_SHAPE[k].s2, fold = k == C406;
  const int8_t (*extra)[8] = k == C420 ? b.w420 : nullptr;
  memset(&l, 0, sizeof l);
  l.planes = planes; l.s2 = s2; l.fold = fold; l.extra = extra ? 2 : 0;
  l.ntap = 9 * planes + (fold ? 3 : 0) + l.extra;
  l.cout = CONV_SHAPE[k].cout; l.R = c.R;
  l.form = l.cout == 1 ? P2_1 : l.cout == 2 ? planes == 4 ? P4_2 : P2_2 : l.cout == 8 ? planes == 1 ? P1S_8 : s2 ? P2S_8 : P2_8
         : planes == 2 ? fold ? P2S1_16 : P2S_16 : extra ? P4X_16 : s2 ? P4S_16 : P4_16;
  for (int o = 0; o < l.cout; o++) {
    int32_t* w = l.w + o;
    for (int dy = 0; dy < 3; dy++)
      for (int g = 0; g < planes; g++)
        for (int dx = 0; dx < 3; dx++, w += l.cout) *w = c.w[(o * 9 + 3 * dy + dx) * 4 + g];
    for (int dy = 0; fold && dy < 3; dy++) {
      uint32_t v = 0;
      for (int dx = 0; dx < 3; dx++) v |= ((uint32_t)c.w[(o * 9 + 3 * dy + dx) * 4 + planes] & 255u) << (8 * dx);
      *w = (int32_t)v; w += l.cout;
    }
    for (int g = 0; extra && g < 2; g++) { int32_t v; memcpy(&v, extra[o] + 4 * g, 4); *w = v; w += l.cout; }
    l.bias[o] = c.bias[o]; l.M[o] = c.M[o];
  }
}
// The pointers of a layer's row: for each input row and plane one pointer to pixel 0 (stride 2: two, the odd pixels' plane and
// the even ones'), then the folded rows', then the extra planes'.
constexpr int MAX_PTRS = 3 * 4 * 2 + 3 + 2;
inline int layer_ptrs(const Layer& l) { return 3 * l.planes * (l.s2 ? 2 : 1) + (l.fold ? 3 : 0) + l.extra; }
inline int tap_pointers(const Layer& l, const uint8_t* const* p, const uint8_t** t) {
  int n = 0;
  for (int k = 0; k < 3 * l.planes; k++) {
    const uint8_t* a = *p++;
    const uint8_t* b = l.s2 ? *p++ : a;                 // the odd pixels, the even ones
    t[n++] = a - 4; t[n++] = b; t[n++] = l.s2 ? a : a + 4;
  }
  for (int k = l.fold * 3 + l.extra; k > 0; k--) t[n++] = *p++;
  return n;
}

// A matching pass as the kernels take it: the sums of absolute differences, numbered search by search and row by row, two by
// two; for each pair one word an output: the weights of the first and the second, twice.
constexpr int MAX_PAIRS = 13;
struct Matcher {
  int r, nsearch, cout, R, nsad, npair;
  alignas(8) int32_t w[16 * MAX_PAIRS];  // [pair * cout + o]
  int32_t bias[16], M[16];
  bool plain;                            // 405's: each output takes one sum only. It is (K sum + C) >> 16 then, limited, whatever the sum
  alignas(8) int32_t K[16];
  int32_t C[16];
  alignas(8) int32_t two[8 * 13];        // 411's weights again, [pair * cout / 2 + o / 2]: of output o the lower half, of o + 1 the upper one
  const uint8_t* wide;                   // as Layer's; plain: C in place of the biases; 411: outputs o and o + 1 by turns, for its block
};
inline bool make_plain(Matcher& m) {
  if (m.nsearch > 1 || m.nsad != m.cout) return false;
  for (int o = 0; o < m.cout; o++) {
    const int w = (int8_t)(m.w[o / 2 * m.cout + o] >> (8 * (o & 1))), most_sum = 16 * 255;
    if (w <= 0) return false;
    for (int k = 0; k < m.npair; k++)                                // the other sums' weights
      if ((m.w[k * m.cout + o] & 0xFFFF) != (k == o / 2 ? w << (8 * (o & 1)) : 0)) return false;
    const int64_t near = (int64_t)w * m.M[o] >> (16 + m.R);
    int64_t K = near > 4 ? near - 4 : 1;
    for (;; K++) {                                                   // the first K for which there is a C
      if (K > near + 4 || K > 65535) return false;
      int64_t least = -((int64_t)1 << 30), most = (int64_t)1 << 30;
      int v = 0;
      for (int s = 0; s <= most_sum; s++)
        for (const int now = satu8(requant(m.bias[o] + w * s, m.M[o], m.R)); v < now; v++) {   // v + 1 is reached at s, and not before
          const int64_t c = ((int64_t)(v + 1) << 16) - K * s;
          if (c > least) least = c;
          if (s && c + K - 1 < most) most = c + K - 1;
        }
      if (v < 255 && ((int64_t)(v + 1) << 16) - 1 - K * most_sum < most) most = ((int64_t)(v + 1) << 16) - 1 - K * most_sum;
      if (least <= most) { m.C[o] = (int32_t)least; break; }
    }
    m.K[o] = (int32_t)K;
  }
  return true;
}
inline const uint8_t* make_wide(uint8_t* mem, const Matcher& m) {
  if (m.r < 2) return make_wide(mem, m.plain ? m.C : m.bias, m.plain ? m.K : m.M, m.cout);
  int32_t* v = (int32_t*)mem;
  for (int o = 0; o < m.cout; o += 2, v += 64) for (int i = 0; i < 32; i++) { v[i] = m.bias[o + (i & 1)]; v[32 + i] = m.M[o + (i & 1)]; }
  static const uint8_t apart[8] = {0, 4, 0, 4, 1, 5, 1, 5};          // vdelta: bytes of two pixels, by turns from the one and the other sum
  for (int i = 0; i < 128; i++) { ((uint8_t*)v)[i] = apart[i & 7]; ((uint8_t*)v)[128 + i] = 4; }
  return mem;
}
inline void make_matcher(Matcher& m, const Blob& b, int which) {
  memset(&m, 0, sizeof m);
  const MatchParams& p = b.match[which];
  m.r = MATCH_SHAPE[which].r; m.nsearch = MATCH_SHAPE[which].nsearch; m.cout = MATCH_SHAPE[which].cout; m.R = p.R;
  const int cells = (2 * m.r + 1) * (2 * m.r + 1);
  m.nsad = cells * m.nsearch; m.npair = (m.nsad + 1) / 2;
  for (int o = 0; o < m.cout; o++) {
    for (int k = 0; k < m.nsad; k++) m.w[k / 2 * m.cout + o] |= (int32_t)(((uint32_t)p.w[o][k / cells][k % cells] & 255u) * 0x10001u << (8 * (k & 1)));
    m.bias[o] = p.bias[o]; m.M[o] = p.M[o];
  }
  m.plain = make_plain(m);
  if (m.r == 2) for (int k = 0; k < m.npair; k++) for (int o = 0; o < m.cout; o += 2)
    m.two[(k * m.cout + o) / 2] = (m.w[k * m.cout + o] & 0xFFFF) | (int32_t)((uint32_t)m.w[k * m.cout + o + 1] << 16);
}

// ---- layout ----------------------------------------------------------------------------------------------------------------
constexpr int MARGIN = 128, MROWS = 6;
inline int plane_stride(int w) { return MARGIN + ((4 * w + 127) & ~127); }
struct Img {
  uint8_t* p;                        // row 0 (slot 0), plane 0, pixel 0; 128-byte aligned
  int w, h, planes, ps, rs;          // ps: bytes from plane to plane; rs = planes * ps: from row to row
  int ring;                          // rows held: row y is in slot y % ring (h: the whole image)
  uint32_t per = 0;                  // 2^32 / ring, rounded up; 0 for a whole image: the DSP has no division, and rows are looked up all the time
};
inline uint8_t* row(const Img& m, int y) { return m.p + (ptrdiff_t)(y - (int)(((uint64_t)(uint32_t)y * m.per) >> 32) * m.ring) * m.rs; }

constexpr int MAX_LEVELS = 10, B_LEVELS = 3;
inline int half(int v, int shift) { const int r = (int)(((int64_t)v + ((int64_t)1 << shift) - 1) >> shift); return r < 1 ? 1 : r; }
inline int levels(int w, int h) {    // as many levels as keep the coarsest one's smaller side at two pixels or more, less one
  const int s = w < h ? w : h;
  int n = MAX_LEVELS;
  while (n > 1 && half(s, n + 1) < 2) --n;
  return n > 2 ? n - 1 : n;
}

// Twice the size along one axis, S from s = ceil(S / 2), as the bilinear filter does it: pixel x lies between the source's
// pixels at[x] and at[x] + 1, u[x] / 128 of the way. The source's edge pixels are repeated outside it. For an even x = 2 k,
// at is k - 1 or k; for an odd one it is k.
inline int up_position(int x, int S, int s, int* u) {
  const int64_t den = 2 * (int64_t)S, num = (int64_t)(2 * x + 1) * s * 256 + S + 128 * den;   // x may be -1: 128 more keep it positive
  const int64_t f = (int64_t)((uint64_t)num / (uint64_t)den) - 256;                           // in 1/256, rounded down
  const int at = (int)(f >> 8);
  *u = (int)(((f & 255) + 1) >> 1);
  return at;
}

// The same for a whole row, for the vector kernels: for each 64 pixels five vectors, one word a pixel: 128 - u and u of the even
// pixels (in every byte), 128 - u and u of the odd ones, and all ones where an even pixel 2 k has at = k.
struct UpX { int S, s; const uint8_t* tab; int before, after; };     // the last two: the edge pixel's share of the pixels -1 and S beside zeros
inline size_t up_bytes_of_table(int S) { return (size_t)((S + 63) / 64) * 5 * 128; }
inline bool make_up(UpX& t, uint8_t* mem, int S, int s) {
  t.S = S; t.s = s; t.tab = mem;
  int e; if (up_position(-1, S, s, &t.before) != -1) return false;
  t.after = up_position(S, S, s, &e) == s - 1 ? 128 - e : 0;
  if (mem) memset(mem, 0, up_bytes_of_table(S));
  for (int x = 0; x < S; x++) {
    int u; const int at = up_position(x, S, s, &u), k = x >> 1;
    if (at != k && (x & 1 || at != k - 1)) return false;
    if (!mem) continue;
    uint8_t* b = mem + (size_t)(x / 64) * 640 + 4 * (k & 31);
    memset(b + (x & 1 ? 256 : 0), 128 - u, 4); memset(b + (x & 1 ? 384 : 128), u, 4);
    if (!(x & 1) && at == k) memset(b + 512, 255, 4);
  }
  return true;
}

namespace ref {

// ---- convolution rows ------------------------------------------------------------------------------------------------------
// p: the layer's pointers. acc0 (or null): one 32-bit value for each output and pixel to add to the sum, acc0[o * step + x].
// add (or null): bytes in the output's own layout, added after the scaling (418).
inline int32_t layer_sum(const Layer& l, const uint8_t* const* t, int o, int x) {
  uint32_t a = (uint32_t)l.bias[o];
  for (int k = 0; k < l.ntap; k++) {
    const uint8_t* s = t[k] + 4 * x;
    const uint32_t w = (uint32_t)l.w[k * l.cout + o];
    for (int j = 0; j < 4; j++) a += (uint32_t)(s[j] * (int32_t)(int8_t)(w >> (8 * j)));
  }
  return (int32_t)a;
}
inline void conv_u8(const Layer& l, const uint8_t* const* p, uint8_t* out, int ps, int W, const uint8_t* add, int addps,
                    const int32_t* acc0, int step) {
  const uint8_t* t[MAX_TAPS];
  tap_pointers(l, p, t);
  for (int o = 0; o < l.cout; o++) {
    uint8_t* d = out + (o / 4) * ps + o % 4;
    for (int x = 0; x < W; x++) {
      int32_t a = layer_sum(l, t, o, x);
      if (acc0) a = (int32_t)((uint32_t)a + (uint32_t)acc0[o * step + x]);
      int v = requant(a, l.M[o], l.R);
      if (add) v = sat16(v + add[(o / 4) * addps + 4 * x + o % 4]);
      d[4 * x] = (uint8_t)satu8(v);
    }
  }
  for (int g = 0; g < (l.cout + 3) / 4; g++) memset(out + g * ps + 4 * W, 0, (size_t)(ps - MARGIN - 4 * W));
}
// One or two 16-bit outputs to a word; add (or null): 16-bit values in the same layout.
inline void conv_s16(const Layer& l, const uint8_t* const* p, uint8_t* out, int ps, int W, const uint8_t* add) {
  const uint8_t* t[MAX_TAPS];
  tap_pointers(l, p, t);
  int16_t* d = (int16_t*)out;
  for (int x = 0; x < W; x++)
    for (int o = 0; o < 2; o++) {
      int v = o < l.cout ? requant(layer_sum(l, t, o, x), l.M[o], l.R) : 0;
      if (add) v = sat16(v + ((const int16_t*)add)[2 * x + o]);
      d[2 * x + o] = (int16_t)v;
    }
  memset(out + 4 * W, 0, (size_t)(ps - MARGIN - 4 * W));
}

// ---- stride 2: a row's odd and even pixels apart ---------------------------------------------------------------------------
// w: the source's width. The outputs have ceil(w / 2) pixels and are zero past the source.
inline void deal_row(const uint8_t* src, int w, uint8_t* odd, uint8_t* even) {
  const int n = (w + 1) / 2, end = (4 * n + 127) & ~127;
  memset(odd, 0, (size_t)end); memset(even, 0, (size_t)end);
  for (int x = 0; x < w; x++) memcpy((x & 1 ? odd : even) + 4 * (x >> 1), src + 4 * x, 4);
}
// One channel (byte 0 of the words) folded: word x = source pixels 2 x - 1, 2 x, 2 x + 1, 0. odd[-1] is read (the margin).
inline void fold_row(const uint8_t* odd, const uint8_t* even, int n, uint8_t* out) {
  const int end = (4 * n + 127) & ~127;
  for (int x = 0; x < end / 4; x++) {
    out[4 * x] = odd[4 * x - 4]; out[4 * x + 1] = even[4 * x]; out[4 * x + 2] = odd[4 * x]; out[4 * x + 3] = 0;
  }
}
// The menu state's part of 428's sums. s[dy]: rows of 16-bit values (one a pixel, zero margins); n: output pixels.
inline void state_sums(const Blob& b, const int16_t* const s[3], int n, int32_t* acc, int step) {
  for (int o = 0; o < 8; o++)
    for (int x = 0; x < n; x++) {
      int64_t a = 0;
      for (int dy = 0; dy < 3; dy++)
        for (int dx = 0; dx < 3; dx++) a += (int32_t)s[dy][2 * x + dx - 1] * b.w428[o][3 * dy + dx];
      acc[o * step + x] = (int32_t)((a + ((int64_t)1 << (b.sh428 - 1))) >> b.sh428);
    }
}

// ---- twice the size --------------------------------------------------------------------------------------------------------
// Bytes (planes of 4 channels): first between the rows a and b, then along x. rim: the filter sees zeros outside the source,
// not its edge pixels again, and the pixels -1 and S are made too, in margins that are zero otherwise (so of a buffer kept for this,
// where no row's last margin is the next one's first).
inline void up_bytes(const uint8_t* a, const uint8_t* b, int srcps, int v, const UpX& up, int planes, bool rim, uint8_t* out, int ps) {
  const int S = up.S, s = up.s;
  for (int g = 0; rim && g <= planes; g++) memset(out + g * ps - MARGIN, 0, MARGIN);
  for (int g = 0; g < planes; g++) {
    const uint8_t* ra = a + g * srcps; const uint8_t* rb = b + g * srcps;
    uint8_t* d = out + g * ps;
    auto t = [&](int x, int j) { const int k = 4 * (rim ? x : clampi(x, 0, s - 1)) + j; return (ra[k] * (128 - v) + rb[k] * v + 64) >> 7; };
    memset(d + 4 * S, 0, (size_t)(ps - MARGIN - 4 * S));
    for (int x = -(int)rim; x < S + (int)rim; x++) {
      int u; const int at = up_position(x, S, s, &u);
      for (int j = 0; j < 4; j++) d[4 * x + j] = (uint8_t)((t(at, j) * (128 - u) + t(at + 1, j) * u + 64) >> 7);
    }
  }
}
// 16-bit pairs; the result is times 2^(7 - shift): shift 6 gives twice the value (flow), 7 the value itself (blend).
inline void up_pairs(const uint8_t* a, const uint8_t* b, int v, const UpX& up, int shift, uint8_t* out, int ps) {
  const int S = up.S, s = up.s;
  const int16_t* ra = (const int16_t*)a; const int16_t* rb = (const int16_t*)b;
  int16_t* d = (int16_t*)out;
  auto t = [&](int x, int j) { const int k = 2 * clampi(x, 0, s - 1) + j; return sat16((ra[k] * (128 - v) + rb[k] * v + 64) >> 7); };
  for (int x = 0; x < S; x++) {
    int u; const int at = up_position(x, S, s, &u);
    for (int j = 0; j < 2; j++) d[2 * x + j] = (int16_t)sat16((t(at, j) * (128 - u) + t(at + 1, j) * u + (1 << (shift - 1))) >> shift);
  }
  memset(out + 4 * S, 0, (size_t)(ps - MARGIN - 4 * S));
}
inline void scale_pairs(uint8_t* row, int W, int k) {      // v = sat16((2 v k + 2^15) >> 16), k / 32768
  int16_t* d = (int16_t*)row;
  for (int x = 0; x < 2 * W; x++) d[x] = (int16_t)sat16((2 * (int64_t)d[x] * k + 32768) >> 16);
}

// ---- matching --------------------------------------------------------------------------------------------------------------
// For every pixel x of row y: the sums of absolute differences between `fixed` at (x, y) and `moved` at (x, y) + flow / 2 (in
// 1/64 steps: pos = (flow + 1) >> 1 in 1/128) + each offset, over all channels; then one weighted sum of them for each output.
// flow[s]: this row's 16-bit pairs of search s, or null for no motion. scratch is unused here.
inline int weight_of(const Matcher& m, int o, int k) { return (int8_t)((uint32_t)m.w[k / 2 * m.cout + o] >> (8 * (k & 1))); }
inline void match_row(const Matcher& m, const Img& moved, const Img& fixed, const uint8_t* const flow[2], int y, uint8_t* out,
                      int ps, void* scratch) {
  (void)scratch;
  const int W = fixed.w, H = fixed.h, r = m.r, N = 2 * r + 1;
  for (int x = 0; x < W; x++) {
    int sad[2][25] = {};
    for (int s = 0; s < m.nsearch; s++) {
      int px = 0, py = 0;
      if (flow[s]) { px = (((const int16_t*)flow[s])[2 * x] + 1) >> 1; py = (((const int16_t*)flow[s])[2 * x + 1] + 1) >> 1; }
      const int u = px & 127, v = py & 127;
      const int X = clampi(x + (px >> 7) - r, -(N + 1), W), Y = clampi(y + (py >> 7) - r, -(N + 1), H);
      for (int g = 0; g < fixed.planes; g++)
        for (int c = 0; c < 4; c++) {
          const int f = row(fixed, y)[g * fixed.ps + 4 * x + c];
          int h[6][5];
          for (int j = 0; j <= N; j++) {
            const uint8_t* q = row(moved, Y + j) + g * moved.ps + 4 * X + c;
            for (int i = 0; i < N; i++) h[j][i] = (q[4 * i] * (128 - u) + q[4 * i + 4] * u + 64) >> 7;
          }
          for (int j = 0; j < N; j++)
            for (int i = 0; i < N; i++) {
              const int d = ((h[j][i] * (128 - v) + h[j + 1][i] * v + 64) >> 7) - f;
              sad[s][j * N + i] += d < 0 ? -d : d;
            }
        }
    }
    for (int o = 0; o < m.cout; o++) {
      int32_t a = m.bias[o];
      for (int s = 0; s < m.nsearch; s++) for (int k = 0; k < N * N; k++) a += sad[s][k] * weight_of(m, o, s * N * N + k);
      out[(o / 4) * ps + 4 * x + o % 4] = (uint8_t)satu8(requant(a, m.M[o], m.R));
    }
    for (int o = m.cout; o & 3; o++) out[(o / 4) * ps + 4 * x + o % 4] = 0;
  }
  for (int g = 0; g < (m.cout + 3) / 4; g++) memset(out + g * ps + 4 * W, 0, (size_t)(ps - MARGIN - 4 * W));
}
// 427: the same without motion, rows given (before[dy]: the previous frame's rows y - 1, y, y + 1).
inline void still_row(const Matcher& m, const uint8_t* const before[3], const uint8_t* now, int srcps, int planes, int W,
                      uint8_t* out, int ps) {
  for (int x = 0; x < W; x++) {
    int sad[9] = {};
    for (int g = 0; g < planes; g++) for (int c = 0; c < 4; c++) for (int k = 0; k < 9; k++) {
      const int d = before[k / 3][g * srcps + 4 * (x + k % 3 - 1) + c] - now[g * srcps + 4 * x + c];
      sad[k] += d < 0 ? -d : d;
    }
    for (int o = 0; o < m.cout; o++) {
      int32_t a = m.bias[o];
      for (int k = 0; k < 9; k++) a += sad[k] * weight_of(m, o, k);
      out[(o / 4) * ps + 4 * x + o % 4] = (uint8_t)satu8(requant(a, m.M[o], m.R));
    }
  }
  for (int g = 0; g < (m.cout + 3) / 4; g++) memset(out + g * ps + 4 * W, 0, (size_t)(ps - MARGIN - 4 * W));
}
// 403: the second half of `c` at (x, y) + flow / 2 (as match_row), between four pixels, zero outside; 16-bit values.
inline void warp_row(const Img& c, const uint8_t* flow, int y, int16_t* out, void* scratch) {
  (void)scratch;
  const int16_t* f = (const int16_t*)flow;
  for (int x = 0; x < c.w; x++) {
    const int px = (f[2 * x] + 1) >> 1, py = (f[2 * x + 1] + 1) >> 1, u = px & 127, v = py & 127;
    const int X = clampi(x + (px >> 7), -2, c.w), Y = clampi(y + (py >> 7), -2, c.h);
    const int16_t* a = (const int16_t*)row(c, Y) + 2 * X + 1; const int16_t* b = (const int16_t*)row(c, Y + 1) + 2 * X + 1;
    const int p = sat16((a[0] * (128 - u) + a[2] * u + 64) >> 7), q = sat16((b[0] * (128 - u) + b[2] * u + 64) >> 7);
    out[x] = (int16_t)sat16((p * (128 - v) + q * v + 64) >> 7);
  }
}

// ---- what the app gets -----------------------------------------------------------------------------------------------------
// The menu mask: 255 / (1 + exp(-state / 256)), from a table of |state| in steps of 8, up to 2040.
inline void mask_row(const uint8_t* table, const uint8_t* state, int W, int16_t* packed, uint8_t* out) {
  const int16_t* s = (const int16_t*)state;                // 16-bit pairs: the state and nothing
  for (int x = 0; x < W; x++) {
    const int v = s[2 * x], a = v < 0 ? (v == -32768 ? 32767 : -v) : v, k = (a + 4) >> 3, t = table[k > 255 ? 255 : k];
    packed[x] = (int16_t)v;
    out[x] = (uint8_t)(v < 0 ? 255 - t : t);
  }
}
inline uint16_t half_float(int v) {                        // v / 64 as an IEEE half, to the nearest even
  if (!v) return 0;
  const int sign = v < 0 ? 0x8000 : 0; uint32_t a = (uint32_t)(v < 0 ? -v : v);
  int p = 15; while (!(a >> p & 1)) p--;
  const int k = p - 10;
  if (k > 0) { const uint32_t odd = a >> k & 1; a = (a + ((1u << (k - 1)) - 1) + odd) >> k; } else a <<= -k;
  return (uint16_t)(sign | (((uint32_t)(p + 14 - 6) << 10) + a));
}
inline void half_row(const int16_t* s, int n, uint16_t* out) { for (int i = 0; i < n; i++) out[i] = half_float(s[i]); }
inline void halves_row(const int16_t* s, int n, uint16_t* first, uint16_t* second) {   // pairs taken apart
  for (int i = 0; i < n; i++) { first[i] = half_float(s[2 * i]); second[i] = half_float(s[2 * i + 1]); }
}

inline void copy_row(const uint8_t* src, int bytes, uint8_t* out) { memcpy(out, src, (size_t)bytes); }
inline void clear_margins(uint8_t* row, int ps, int planes) { for (int g = 0; g <= planes; g++) memset(row + (ptrdiff_t)g * ps - MARGIN, 0, MARGIN); }
inline void fetch(const uint8_t*, int, int, int) {}        // (rows a stage is about to read from main memory)
inline void rest() { for (volatile int k = 0; k < 16; k = k + 1) {} }                 // nothing to do just now

}  // namespace ref
}  // namespace l4
