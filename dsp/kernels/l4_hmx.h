// SPDX-License-Identifier: GPL-3.0-or-later
// LSFG 4's convolutions on the matrix unit (HMX) of the Hexagon V73: the same bytes as l4_spec.h's, from one thread that needs no
// vector unit. The unit multiplies a tile, 64 positions of 32 unsigned bytes, by a 32 x 32 matrix of signed bytes for each position,
// adds that to 64 x 32 sums, and turns the sums into bytes by itself (Scaling in l4_spec.h).
//
// A position is 8 pixels of a plane's row, so a tap needs one tile with a band of weights, and one more for the pixels across the
// position's edge. A read of a plane serves two output planes at once.
//
// Everything a convolution needs of its image is in its layout (a sheet), so that no vector instruction prepares or finishes one:
//   the rows of a plane lie one after another: a tile, 2 KB, covers several short ones;
//   an image of twice or four times the output's size is in 2 x 2 or 4 x 4 planes of its phases: stride 2 then reads whole planes;
//   the output's margins and what lies past the image come out as zeros: a read of a mask (255 inside) carries the bias.
#pragma once
#include "l4_spec.h"

namespace l4 {
namespace hmx {

// ---- the unit ----------------------------------------------------------------------------------------------------------------
// multiply: adds n tiles to the sums. A tile: 64 positions from a[k] + by on, of the channels (a[k] & 31) to (ar & 31) each, times
// weights w[k] for 64 outputs (sets = 2) or 32: for every four channels 32 words of four weights, the second 32 outputs' after the
// first's; wr: their bytes less one. Reads up to two entries past the ends of a and w.
// put: 64 x 32 sums, scaled by a table of 32 scales and, 128 bytes on, 32 biases, to 2 KB at o; the sums are cleared, and the second 32
// outputs' come next. ctl: 0: limited to a byte, 2: its low eight bits.
constexpr int TILE = 2048;
#ifdef __hexagon__
// The unit's instructions as words with fixed registers: only Qualcomm's own assembler knows them. Each is what that one makes of the
// text beside it. A thread issues a packet every two or three cycles and the unit takes six for a tile: hence two packets a tile.
#define L4_R(n, r, v) register uint32_t n __asm__(#r) = (uint32_t)(v)
template <int SETS>
inline void multiply(const uintptr_t* a, const uint8_t* const* w, int n, int by, uint32_t ar, uint32_t wr) {
  if (n <= 0) return;
  L4_R(r1, r1, ar); L4_R(r3, r3, wr); L4_R(r4, r4, by); L4_R(r6, r6, n); L4_R(r8, r8, (uintptr_t)a); L4_R(r9, r9, (uintptr_t)w);
#define L4_LOOP(weights) __asm__ __volatile__( \
    "{ r5 = memw(r8++#4); r7 = memw(r9++#4) }\n" \
    "{ loop0(1f,r6); r5 = memw(r8++#4); r0 = add(r5,r4) }\n" \
    "{ r2 = r7; r7 = memw(r9++#4) }\n" \
    ".p2align 4\n" \
    "1:\n.word 0xf3054400, 0x70674002, 0x920041f1, " weights "\n"  /* { r0 = add(r5,r4); r2 = r7; activation.ub = mxmem(r0,r1):single:cm; weight.b = mxmem(r2,r3)[:deep] } */ \
    "{ r5 = memw(r8++#4); r7 = memw(r9++#4) }:endloop0\n" \
    : "+r"(r8), "+r"(r9) : "r"(r1), "r"(r3), "r"(r4), "r"(r6) : "r0", "r2", "r5", "r7", "lc0", "sa0", "usr", "memory")
  if (SETS == 2) L4_LOOP("0x9202e3e8"); else L4_LOOP("0x9202e3e0");
#undef L4_LOOP
}
inline void clear() { __asm__ __volatile__(".word 0xa6e0c011" : : : "memory"); }                      // mxclracc
inline void put(uint8_t* o, const uint8_t* table, int ctl) {
  L4_R(r0, r0, (uintptr_t)table); L4_R(r1, r1, 0x7e0); L4_R(r2, r2, ctl); L4_R(r3, r3, (uintptr_t)o);
  __asm__ __volatile__(".word 0x9200c3fe\n.word 0xa6e2d710\n.word 0xa6e3c119"  // bias = mxmem2(r0); cvt.ub = acc(r2); mxmem(r3,r1):cm = cvt
                       : : "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
inline void settle() { __asm__ __volatile__(".word 0xa840c000" : : : "memory"); }                     // syncht: the unit's stores are in memory
#undef L4_R
#else
// The same in plain C++, one unit a thread: for the tests on other machines.
struct Sums { int32_t s[2][64][32]; };
inline Sums& sums() { static thread_local Sums a; return a; }
template <int SETS>
inline void multiply(const uintptr_t* a, const uint8_t* const* w, int count, int by, uint32_t ar, uint32_t) {
  for (int k = 0; k < count; k++) {
    const int c0 = (int)(a[k] & 31) & ~3, c1 = (int)(ar & 31), n = (c1 + 4 - c0) / 4;
    const uint8_t* const p = (const uint8_t*)(a[k] & ~(uintptr_t)31) + by;
    for (int set = 0; set < SETS; set++) for (int c = c0; c <= c1; c++) {
      int16_t v[32]; bool any = false;
      for (int o = 0; o < 32; o++) { v[o] = (int8_t)w[k][(set * n + (c - c0) / 4) * 128 + 4 * o + (c & 3)]; any |= v[o] != 0; }
      if (any) for (int i = 0; i < 64; i++) { int32_t* const s = sums().s[set][i]; const int16_t in = p[32 * i + c]; for (int o = 0; o < 32; o++) s[o] += (int16_t)(v[o] * in); }   // (at most 255 x 128)
    }
  }
}
inline void clear() { memset(&sums(), 0, sizeof(Sums)); }
inline void put(uint8_t* out, const uint8_t* table, int ctl) {
  Sums& a = sums();
  for (int o = 0; o < 32; o++) {
    uint32_t k; int32_t bias; memcpy(&k, table + 4 * o, 4); memcpy(&bias, table + 128 + 4 * o, 4);
    const int q = 20 - (int)(k >> 10 & 31), S = 2048 + 2 * (int)(k & 1023) + (int)(k >> 31);
    for (int i = 0; i < 64; i++) {
      const int64_t t = q > 0 ? ((int64_t)a.s[0][i][o] + bias) >> q : ((int64_t)a.s[0][i][o] + bias) * (1 << -q), v = ((2 * t + 1) * S) >> 16;
      out[32 * i + o] = (uint8_t)(ctl & 2 ? v : v < 0 ? 0 : v > 255 ? 255 : v);
    }
  }
  memcpy(a.s[0], a.s[1], sizeof a.s[0]); memset(a.s[1], 0, sizeof a.s[1]);
}
inline void settle() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
#endif

// ---- images -------------------------------------------------------------------------------------------------------------------
// A sheet is an Img whose rows of one plane lie one after another: rs from row to row, ps from plane to plane. An image in s x s
// phases has pixel (s x + px, s y + py) of its group g of four channels in plane (py * s + px) * groups + g at (x, y). A row is MARGIN
// zeros, the pixels and zeros; `block` of them fill whole tiles. The rows are a ring of whole blocks, with zeros before and after.
//
// A chain of convolutions goes through its sheets block by block, all of them for one block before the next. That needs an input's
// row below the block, so each sheet holds its image one row further down than the one before (Img::top): then two blocks of each
// are enough, and nothing waits. What lies above and below an image are zeros.
// (Room for one pixel more: the one after a row's last can be read before the next row, whose margin follows, is begun.)
inline int sheet_pitch(int w, int block) { const int a = TILE / block > 128 ? TILE / block : 128; return (MARGIN + 4 * w + 4 + a - 1) & ~(a - 1); }
inline int sheet_guard(int pitch, int rows) { return (pitch * rows + TILE - 1) & ~(TILE - 1); }
inline size_t sheet_bytes(const Img& m, int zeros) { return (size_t)m.planes * m.ps + sheet_guard(m.rs, zeros); }
// w, h: a phase's; blocks: how many are kept, two or all that the chain goes through; zeros: rows before and after; mem: at a multiple of TILE
inline Img make_sheet(uint8_t* mem, int w, int h, int planes, int block, int blocks, int top, int zeros) {
  Img m; m.w = w; m.h = h; m.planes = planes; m.top = top; m.ring = block * blocks; m.per = (uint32_t)((((uint64_t)1 << 32) + (uint64_t)m.ring - 1) / (uint64_t)m.ring); m.rs = sheet_pitch(w, block);
  m.ps = m.rs * m.ring + sheet_guard(m.rs, zeros); m.p = mem + sheet_guard(m.rs, zeros) + MARGIN;
  return m;
}
inline uint8_t* sheet_row(const Img& m, int y) { return row(m, y - m.top); }          // y: of the sheet, not of its image

// ---- layers ------------------------------------------------------------------------------------------------------------------
enum { IN, SECOND, MASK, NSRC };         // what a read reads: the input; 418's or 420's second one; the mask
struct Read { uint8_t src, plane; int8_t dy, edge; };   // dy: rows of the sheet, never below the block's; edge: -1, 1: only the pixel before a position, after it
constexpr int MAX_READS = 64;
struct UnitLayer {
  int s, t, groups;                      // phases of the input and of the output along an axis; output planes a phase
  int whole[4], before[4], nread[4];     // the reads of whole tiles; and those of the pixel before a position; and those of the one after it
  Read read[4][MAX_READS];               // for each phase of the output, in this order
  const uint8_t* w[4][2][MAX_READS + 2]; // each read's weights for each two output planes (many are the same)
  const uint8_t* table;                  // for each output plane the scales and biases
  bool pairs;
};
// l: the layer; t: the phases of the output along an axis; down, down2: how much lower the output's image lies in its sheet than the
// input's and the second one's (stride 2 reads no row below: 0 will do); mem: null to count the bytes. -> bytes, 0: a layer it cannot take
inline size_t make_unit(UnitLayer& u, const Layer& l, int t, int down, int down2, uint8_t* mem) {
  const int stride = l.s2 ? 2 : 1, s = u.s = t * stride, in_groups = l.planes + l.fold, cout = l.cout;
  u.t = t; u.pairs = cout <= 2; u.groups = u.pairs ? 1 : cout / 4;
  const size_t whole = u.pairs ? 1024 : 2048, edge = u.pairs ? 128 : 256;       // one set of 32 outputs, or two
  size_t used = 0;
  auto take = [&](size_t n) { uint8_t* m = mem ? mem + used : nullptr; used += n; return m; };
  auto word = [&](int tap, int o) { return (uint32_t)l.w[tap * cout + o]; };
  // the mask's weight W: 255 W more than a margin's sum can reach, so W times the mask less 255 W in the bias changes nothing inside
  int32_t W[16] = {}; int masks = 0;
  if (!u.pairs) {
    for (int o = 0; o < cout; o++) {
      int side[4] = {};                  // the largest sums of the taps to the right, to the left, above and below
      for (int k = 0; k < 9 * in_groups; k++) {
        const int g = k / 3 % in_groups, dy = k / 3 / in_groups, dx = k % 3;
        for (int j = 0; j < 4; j++) {
          int v = 0;
          if (g < l.planes) v = (int8_t)(word((dy * l.planes + g) * 3 + dx, o) >> (8 * j)); else if (!j) v = (int8_t)(word(9 * l.planes + dy, o) >> (8 * dx));
          if (v > 0) { if (dx == 2) side[0] += v; if (dx == 0) side[1] += v; if (dy == 0) side[2] += v; if (dy == 2) side[3] += v; }
        }
      }
      int most = 0;                      // (what is outside sees the image on one side)
      for (int v : side) if (v > most) most = v;
      W[o] = most + l.bias[o] / 255 + 1;
      if (W[o] > 0 && (W[o] + 507) / 508 > masks) masks = (W[o] + 507) / 508;
    }
    for (int o = 0; o < cout; o++) W[o] = W[o] > 0 ? (W[o] + masks - 1) / masks * masks : 0;
  }
  int owns = 0;                          // 418: how many reads its own first output needs
  if (l.own[0]) for (int o = owns = 1; o <= cout; o++) while (l.own[o - 1] - l.own[o - 1] / owns * (owns - 1) > 127) owns++, o = 1;

  for (int f = 0; f < t * t; f++) {
    Read* const r = u.read[f];
    const int py = f / t, px = f % t;
    int n = 0;
    auto find = [&](int plane, int dy, int edge) {
      for (int k = 0; k < n; k++) if (r[k].src == IN && r[k].plane == plane && r[k].dy == dy && r[k].edge == edge) return k;
      r[n].src = IN; r[n].plane = (uint8_t)plane; r[n].dy = (int8_t)dy; r[n].edge = (int8_t)edge;
      return n++;
    };
    struct Tap { int plane, dy, dx; };
    auto place = [&](int dy, int dx, int g) {
      const int Y = stride * py + dy + s, X = stride * px + dx + s;                       // (s more: never below zero)
      return Tap{(Y % s * s + X % s) * in_groups + g, Y / s - 1 - down, X / s - 1};
    };
    for (int pass = 0; pass < 3; pass++) {
      for (int dy = -1; dy < 2; dy++) for (int g = 0; g < in_groups; g++) for (int dx = -1; dx < 2; dx++) {
        const Tap a = place(dy, dx, g);
        if (a.dy > 0) return 0;
        if (!pass) find(a.plane, a.dy, 0); else if (a.dx == 2 * pass - 3) find(a.plane, a.dy, a.dx);
      }
      if (pass) { (pass == 1 ? u.before : u.nread)[f] = n; continue; }
      for (int g = 0; g < l.extra; g++) r[n++] = Read{SECOND, (uint8_t)g, (int8_t)-down2, 0};          // 420: the even pixels of the even rows
      for (int g = 0; owns && g < u.groups; g++) for (int k = 0; k < owns; k++) r[n++] = Read{SECOND, (uint8_t)(f * u.groups + g), (int8_t)-down2, 0};
      for (int k = 0; k < masks; k++) r[n++] = Read{MASK, 0, 0, 0};
      u.whole[f] = n;
      if (n > MAX_READS - 3 * in_groups * 2) return 0;
    }
    for (int pair = 0; pair < (u.groups + 1) / 2; pair++) {
      const uint8_t** const w = u.w[f][pair];
      if (f >= t) { memcpy(w, u.w[f - t][pair], sizeof u.w[f][pair]); continue; }       // the same taps on other planes, in the same order
      int owned = 0, masked = 0;
      for (int k = 0; k < n; k++) {
        const bool own = r[k].src == SECOND && !l.extra, mask = r[k].src == MASK;
        if (own && owned++ % owns > 1) { w[k] = w[k - 1]; continue; }                     // the first read, then the others
        if (mask && masked++) { w[k] = w[k - 1]; continue; }
        if (f && (own || mask)) { int i = 0; while (u.read[0][i].src != r[k].src) i++; w[k] = u.w[0][pair][i + (own ? owned - 1 : 0)]; continue; }
        w[k] = take(r[k].edge ? edge : whole);
        if (mem) memset((void*)w[k], 0, r[k].edge ? edge : whole);
      }
      if (!mem) continue;
      // the weights `v` of one input pixel of read k for output q, dx pixels away
      auto put_word = [&](int k, int q, int dx, uint32_t v) {
        uint8_t* const d = (uint8_t*)w[k]; const int set = q / 4 % 2, j = q % 4;
        if (r[k].edge) { memcpy(d + 128 * set + 4 * (j + (r[k].edge > 0 ? 28 : 0)), &v, 4); return; }
        for (int i = 0; i < 8; i++) if (i + dx >= 0 && i + dx < 8) memcpy(d + 1024 * set + 128 * (i + dx) + 4 * (4 * i + j), &v, 4);
      };
      for (int q = pair * 8; q < pair * 8 + 8 && q < (u.pairs ? 2 * cout : cout); q++) {
        const int o = u.pairs ? q / 2 : q;                                                // pairs: the low byte, the high one
        for (int dy = -1; dy < 2; dy++) for (int g = 0; g < in_groups; g++) for (int dx = -1; dx < 2; dx++) {
          const Tap a = place(dy, dx, g);
          const uint32_t v = g < l.planes ? word(((dy + 1) * l.planes + g) * 3 + dx + 1, o) : word(9 * l.planes + dy + 1, o) >> (8 * (dx + 1)) & 255u;
          put_word(find(a.plane, a.dy, 0), q, a.dx, v);
          if (a.dx) put_word(find(a.plane, a.dy, a.dx), q, 0, v);
        }
        int nth = 0;
        for (int k = 0; k < u.whole[f]; k++) {
          if (r[k].src == SECOND && l.extra) put_word(k, q, 0, word(9 * l.planes + 3 * l.fold + r[k].plane, o));
          else if (r[k].src == SECOND && r[k].plane % u.groups == o / 4) {
            const int each = l.own[o] / owns;
            if (nth < 2) put_word(k, q, 0, (uint32_t)(nth ? each : l.own[o] - each * (owns - 1)) << (8 * (o % 4)));
            nth++;
          } else if (r[k].src == MASK) {
            uint32_t v = 0; int left = W[o] / masks;
            for (int c = 0; c < 4; c++) { const int b = left > 127 ? 127 : left; v |= (uint32_t)b << (8 * c); left -= b; }
            put_word(k, q, 0, v);
          }
        }
      }
    }
  }
  uint8_t* const table = take((size_t)u.groups * 256);
  u.table = table;
  for (int q = 0; table && q < 4 * u.groups; q++) {
    const int o = u.pairs ? (q / 2 < cout ? q / 2 : 0) : q;
    // bytes: S / 2^(15 + q) as 2^(e - 24) (1 + m / 1024 + x / 2048); pairs: the sum shifted, its bits 0 to 7 and 8 to 15
    const int e = u.pairs ? 24 - l.q[o] - 8 * (q % 2) : 20 - l.q[o];
    const uint32_t scale = u.pairs ? (uint32_t)e << 10 : (uint32_t)(l.S[o] - 2048) >> 1 | (uint32_t)e << 10 | (uint32_t)(l.S[o] & 1) << 31;
    uint32_t* d = (uint32_t*)(table + 256 * (q / 4)) + q % 4;
    for (int i = 0; i < 8; i++) { d[4 * i] = scale; d[4 * i + 32] = (uint32_t)(l.bias[o] - 255 * W[o]); }
  }
  return used;
}

// ---- a block of rows ----------------------------------------------------------------------------------------------------------
// The mask of a phase of w x h pixels: `block` rows of zeros, rows with 255 in the four bytes of each pixel, as many as a block can
// have, `block` rows of zeros. A block's part of it is where its first and its last rows inside are right.
inline size_t mask_bytes(int h, int block, int rs) { return (size_t)(2 * block + (h < block ? h : block)) * rs; }
inline void make_mask(uint8_t* mask, int w, int h, int block, int rs) {
  memset(mask, 0, mask_bytes(h, block, rs));
  for (int i = 0; i < h && i < block; i++) memset(mask + (ptrdiff_t)(block + i) * rs + MARGIN, 255, (size_t)4 * w);
}
inline const uint8_t* mask_at(const uint8_t* mask, int h, int top, int y, int block, int rs) {            // null: nothing of the block is inside
  const int above = top - y, left = top + h - y;
  if (above >= block || left <= 0) return nullptr;
  return mask + (ptrdiff_t)(above > 0 ? block - above : left >= block ? block : block + (h < block ? h : block) - left) * rs;
}
// Zeros, `bytes` a multiple of TILE. table: 256 bytes of zeros
inline void wipe(uint8_t* p, size_t bytes, const uint8_t* table) { clear(); for (size_t i = 0; i < bytes; i += TILE) put(p + i, table, 0); }
inline void wipe_guards(const Img& m, const uint8_t* table) {
  const int n = m.ps - m.rs * m.ring;
  for (int g = 0; g <= m.planes; g++) wipe(m.p - MARGIN - n + (ptrdiff_t)g * m.ps, (size_t)n, table);
}

// One convolution of a chain. mask[f]: the output phase f's mask, of rows[f] rows.
struct Pass { const UnitLayer* u; Img in, second, out; const uint8_t* mask[4]; int rows[4]; };
template <int SETS>
inline void read(int edge, const uintptr_t* a, const uint8_t* const* w, int n, int by) {            // edge: the last channel, and the weights' bytes
  multiply<SETS>(a, w, n, by, TILE | 0x7e0 | (edge > 0 ? 3 : 31), SETS * (edge ? 128 : 1024) - 1);
}
template <int SETS>
inline void reads(const UnitLayer& u, int f, const uintptr_t* a, const uint8_t* const* w, int by) {
  const int k = u.whole[f], j = u.before[f];
  read<SETS>(0, a, w, k, by); read<SETS>(-1, a + k, w + k, j - k, by); read<SETS>(1, a + j, w + j, u.nread[f] - j, by);
}
// Rows y .. y + block - 1 of its output's sheet, y a multiple of block. zeros: a table for wipe
inline void conv_block(const Pass& p, int y, int block, const uint8_t* zeros) {
  const UnitLayer& u = *p.u; const Img &in = p.in, &out = p.out;
  static constexpr int shift[3] = {28 - 32, 0, 32};
  const int ps[NSRC] = {in.ps, p.second.ps, 0}, rs[NSRC] = {in.rs, p.second.rs, 0};
  const uint8_t* const from[2] = {sheet_row(in, y) - MARGIN, sheet_row(p.second, y) - MARGIN};
  uint8_t* const first = sheet_row(out, y) - MARGIN;
  // Rows across a ring's end: a read finds the zeros before the first one there, and a second read finds them everywhere else.
  const int round[NSRC] = {y && from[IN] == in.p - MARGIN ? in.ring * in.rs : 0, y && from[SECOND] == p.second.p - MARGIN ? p.second.ring * p.second.rs : 0, 0};
  const bool rounds = round[IN] || round[SECOND];
  uintptr_t a[MAX_READS + 2];
  for (int f = 0; f < u.t * u.t; f++) {
    const Read* const r = u.read[f];
    const int n = u.nread[f];
    const uint8_t* const mask = mask_at(p.mask[f], p.rows[f], out.top, y, block, out.rs);
    uint8_t* const o = first + (ptrdiff_t)(f * u.groups) * out.ps;
    if (!mask) { for (int g = 0; g < u.groups; g++) wipe(o + (ptrdiff_t)g * out.ps, (size_t)block * out.rs, zeros); continue; }
    const uint8_t* const at[NSRC] = {from[IN], from[SECOND], mask};
    for (int k = 0; k < n; k++) a[k] = (uintptr_t)at[r[k].src] + (uintptr_t)(ptrdiff_t)(r[k].plane * ps[r[k].src] + r[k].dy * rs[r[k].src] + shift[r[k].edge + 1]);
    const int g2 = (u.groups + 1) / 2;
    for (int by = 0; by < block * out.rs; by += TILE) for (int pair = 0; pair < g2; pair++) {
      u.pairs ? reads<1>(u, f, a, u.w[f][pair], by) : reads<2>(u, f, a, u.w[f][pair], by);
      if (rounds) for (int k = 0; k < n; k++) if (by < -r[k].dy * rs[r[k].src] && round[r[k].src]) {
        const uintptr_t one[3] = {a[k] + (uintptr_t)round[r[k].src]};
        u.pairs ? read<1>(r[k].edge, one, &u.w[f][pair][k], 1, by) : read<2>(r[k].edge, one, &u.w[f][pair][k], 1, by);
      }
      uint8_t* const to = o + (ptrdiff_t)(pair * 2) * out.ps + by;
      put(to, u.table + 512 * pair, u.pairs ? 2 : 0);
      if (!u.pairs) put(to + out.ps, u.table + 512 * pair + 256, 0);
    }
  }
}

}  // namespace hmx
}  // namespace l4
