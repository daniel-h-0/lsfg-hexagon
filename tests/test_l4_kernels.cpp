// SPDX-License-Identifier: GPL-3.0-or-later
// Every vector kernel of l4_hvx.h against its definition in l4_spec.h, on random rows of random widths: the same bytes, tails and
// margins included. Runs on a PC with the SDK's emulation library and on the DSP's simulator (tests/run.sh: HEXAGON_NATIVE).
//   test_l4_kernels [rounds] [a "TFL4" file: real weights instead of random ones]
#include <stdio.h>
#include <stdlib.h>

#include "l4_hvx.h"
using namespace l4;

static uint64_t seed = 88172645463325252ull;
static uint32_t rnd() { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (uint32_t)(seed >> 16); }
static int in(int lo, int hi) { return lo + (int)(rnd() % (uint32_t)(hi - lo + 1)); }

static constexpr size_t ROOM = 1 << 20;
#ifndef L4_FAST_MEMORY
static uint8_t fast[5 * ROOM] __attribute__((aligned(4096)));
#define L4_FAST_MEMORY fast
#endif
static uint8_t *A, *B, *C, *OUT, *GATHER;
static uint8_t want[ROOM] __attribute__((aligned(128)));
static int failures, checks;

static void noise(uint8_t* p, size_t n, int kind) {   // 0 noise, 1 extremes, 2 smooth
  uint8_t v = 0;
  for (size_t i = 0; i < n; i++) {
    if (kind == 0) p[i] = (uint8_t)rnd();
    else if (kind == 1) p[i] = rnd() & 1 ? 255 : 0;
    else { if (!(i & 15)) v = (uint8_t)rnd(); p[i] = (uint8_t)(v + (rnd() & 7)); }
  }
}
template <class F> static void compare(const char* what, size_t bytes, int a, int b, F run) {
  for (int k = 0; k < 2; k++) {
    memset(OUT, 0xA5, bytes);
    run(k == 0);
    if (!k) memcpy(want, OUT, bytes);
  }
  checks++;
  if (!memcmp(want, OUT, bytes)) return;
  size_t i = 0;
  while (want[i] == OUT[i]) i++;
  if (failures++ < 20) printf("%s (%d, %d): byte %u is %u, not %u\n", what, a, b, (unsigned)i, OUT[i], want[i]);
}
static Img image(uint8_t* mem, int w, int h, int planes) {   // zero margins and tails, noise inside
  Img m;
  m.w = w; m.h = h; m.planes = planes; m.ps = plane_stride(w); m.rs = m.ps * planes; m.ring = h;
  m.p = mem + MROWS * m.rs + MARGIN;
  memset(mem, 0, (size_t)(h + 2 * MROWS) * m.rs + MARGIN);
  const int kind = in(0, 2);
  for (int y = 0; y < h; y++) for (int g = 0; g < planes; g++) noise(row(m, y) + g * m.ps, 4 * w, kind);
  return m;
}
static int width() { return rnd() & 1 ? in(1, 100) : in(1, 330); }
static Blob blob;
static bool alone;                   // 405's outputs take one sum each
static void weights(ConvParams& c, int cout, bool s2) {
  memset(&c, 0, sizeof c);
  c.cout = cout; c.R = cout < 8 ? in(8, 12) : cout == 8 && !s2 ? in(1, 10) : in(3, 12);   // (what the scaling takes)
  for (int o = 0; o < cout; o++) {
    for (int k = 0; k < 36; k++) { uint8_t b[4]; noise(b, 4, in(0, 1)); memcpy(&c.w[o * 36 + k], b, 4); }
    c.bias[o] = in(-3000000, 3000000); c.M[o] = in(1 << 28, 0x7FFFFFFF);
  }
}
static void random_blob() {
  for (int k = 0; k < NCONV; k++) weights(blob.conv[k], CONV_SHAPE[k].cout, CONV_SHAPE[k].s2);
  for (int k = 0; k < NMATCH; k++) {
    MatchParams& m = blob.match[k];
    m.r = MATCH_SHAPE[k].r; m.nsearch = MATCH_SHAPE[k].nsearch; m.cout = MATCH_SHAPE[k].cout; m.R = in(3, 12);
    noise((uint8_t*)m.w, sizeof m.w, in(0, 1));
    for (int o = 0; o < 16; o++) { m.bias[o] = in(-300000, 300000); m.M[o] = in(1 << 28, 0x7FFFFFFF); }
    if (k == M405 && (alone = rnd() % 4)) {                       // one sum an output, in the range that make_plain takes
      memset(m.w, 0, sizeof m.w); m.R = in(6, 9);
      for (int o = 0; o < 9; o++) { const int w = in(1, 127); m.w[o][0][o] = (int8_t)w; m.bias[o] = in(-2000 * w, 100 * w); }
    }
  }
  blob.sh428 = in(1, 12);
  for (int o = 0; o < 8; o++) for (int k = 0; k < 9; k++) blob.w428[o][k] = (int16_t)in(-6000, 6000);
  noise((uint8_t*)blob.w420, sizeof blob.w420, 0);
}

static void convolutions(int round) {
  static Layer l;
  const int k = round % NCONV, W = width(), ps = plane_stride(W);
  if (!make_layer(l, blob, k)) { failures++; printf("layer %d refused\n", k); return; }
  l.wide = make_wide(C + ROOM - WIDE, l, l.cout);
  const Img src = image(A, W, 30, 1), more = image(B, W, 6, 4);
  noise(src.p - MARGIN, (size_t)30 * src.rs, in(0, 2));      // margins may hold anything here: what is read is defined
  const uint8_t* p[MAX_PTRS];
  for (int j = 0; j < layer_ptrs(l); j++) p[j] = row(src, j);
  int32_t* const acc = (int32_t*)C;
  const int step = (W + 31) & ~31;
  for (int i = 0; i < 16 * step; i++) acc[i] = i % step < W ? in(-2000000, 2000000) : 0;
  if (l.cout < 8) {
    const bool add = k != C431 && rnd() & 1;
    if (add) for (int x = 0; x < 2 * W; x++) ((int16_t*)row(more, 0))[x] = (int16_t)rnd();
    compare("conv_s16", (size_t)ps, k, W, [&](bool r) { r ? ref::conv_s16(l, p, OUT, ps, W, add ? row(more, 0) : nullptr) : hvx::conv_s16(l, p, OUT, ps, W, add ? row(more, 0) : nullptr); });
  } else {
    const uint8_t* const add = k == C418 ? row(more, 1) : nullptr;
    const int32_t* const sums = k == C428 ? acc : nullptr;
    compare("conv_u8", (size_t)4 * ps, k, W, [&](bool r) { r ? ref::conv_u8(l, p, OUT, ps, W, add, more.ps, sums, step) : hvx::conv_u8(l, p, OUT, ps, W, add, more.ps, sums, step); });
  }
}
static void halving() {
  const int w = width(), n = (w + 1) / 2, ps = plane_stride(n);
  const Img a = image(A, w, 3, 1);
  noise(a.p + 4 * w, (size_t)(a.ps - MARGIN - 4 * w), 0);
  compare("deal_row", (size_t)2 * ps, w, 0, [&](bool r) { r ? ref::deal_row(row(a, 0), w, OUT, OUT + ps) : hvx::deal_row(row(a, 0), w, OUT, OUT + ps); });
  const int quarter = (w + 3) / 4, qs = plane_stride(quarter);
  compare("deal4_row", (size_t)4 * qs, w, 0, [&](bool r) { r ? ref::deal4_row(row(a, 0), w, OUT, qs) : hvx::deal4_row(row(a, 0), w, OUT, qs); });
  compare("undeal_row", (size_t)ps * 2, w, 0, [&](bool r) { r ? ref::undeal_row(row(a, 1), row(a, 2), w, OUT) : hvx::undeal_row(row(a, 1), row(a, 2), w, OUT); });
  const Img o = image(B, n, 3, 1);
  noise(row(o, 0) - 4, 4, 0);
  compare("fold_row", (size_t)ps, n, 0, [&](bool r) { r ? ref::fold_row(row(o, 0), row(o, 1), n, OUT) : hvx::fold_row(row(o, 0), row(o, 1), n, OUT); });
  const int step = (n + 31) & ~31;
  const int16_t* s[3];
  for (int k = 0; k < 3; k++) { int16_t* v = (int16_t*)(B + k * 8192 + 128); memset(v - 64, 0, 4096); for (int x = 0; x < w; x++) v[x] = (int16_t)in(-8000, 8000); s[k] = v; }
  compare("state_sums", (size_t)32 * step, n, 0, [&](bool r) {
    if (r) { memset(OUT, 0, (size_t)32 * step); ref::state_sums(blob, s, n, (int32_t*)OUT, step); } else hvx::state_sums(blob, s, n, (int32_t*)OUT, step); });
}
static void doubling() {
  const int w = in(1, 640), k = in(0, 3), S = half(w, k), s = half(w, k + 1);
  UpX up;
  if (!make_up(up, C, S, s)) { failures++; printf("make_up refuses %d from %d\n", S, s); return; }
  const Img a = image(A, s, 2, 4);
  const int v = in(0, 127), ps = plane_stride(S);
  for (int rim = 0, planes = in(1, 2) * 2; rim < 2; rim++, planes = 2)
    compare("up_bytes", (size_t)planes * ps + MARGIN, S, s * 2 + rim, [&](bool r) {
      (r ? ref::up_bytes : hvx::up_bytes)(row(a, 0), row(a, 1), a.ps, v, up, planes, rim, OUT + MARGIN, ps); });
  const int shift = in(6, 7);
  if (rnd() & 1) for (int y = 0; y < 2; y++) for (int x = 0; x < 2 * s; x++) ((int16_t*)row(a, y))[x] = (int16_t)in(-900, 900);
  compare("up_pairs", (size_t)ps, S, s, [&](bool r) { (r ? ref::up_pairs : hvx::up_pairs)(row(a, 0), row(a, 1), v, up, shift, OUT, ps); });
  const int by = in(0, 32767);
  compare("scale_pairs", (size_t)a.ps - MARGIN, s, by, [&](bool r) { memcpy(OUT, row(a, 0), (size_t)a.ps - MARGIN); (r ? ref::scale_pairs : hvx::scale_pairs)(OUT, s, by); });
}
static void motion(int16_t* f, int W, int kind) {        // none, one shift, gentle, wild, the ends of the range, blocks of nearly even steps, and of a few such groups
  const int bx = in(-2000, 2000), by = in(-900, 900);
  if (kind >= 5) {
    int at[4][2], groups = 1;
    for (int x = 0, X = 0, Y = 0, dx = 0, dy = 0; x < W; x++) {
      if (!(x & 31)) { groups = kind < 7 ? 1 : in(2, 4); for (auto& a : at) { a[0] = in(-9, 9); a[1] = in(-4, 4); } at[0][0] = in(-4, 3); at[0][1] = in(-3, 2); dx = in(0, kind < 7 ? 9 : 3); dy = in(0, kind < 7 ? 5 : 1); }
      const int g = in(0, groups - 1);
      X = at[g][0]; Y = at[g][1];
      f[2 * x] = (int16_t)(256 * (X + in(0, dx)) + in(0, 254)); f[2 * x + 1] = (int16_t)(256 * (Y + in(0, dy)) + in(0, 254));
    }
    memset(f + 2 * W, 0, (size_t)((4 * W + 127) & ~127) - 4 * W);
    return;
  }
  for (int x = 0; x < W; x++) {
    f[2 * x] = (int16_t)(kind == 0 ? 0 : kind == 1 ? bx : kind == 2 ? bx + in(-100, 150) : kind == 3 ? in(-9000, 9000) : rnd() & 1 ? 32767 : -32768);
    f[2 * x + 1] = (int16_t)(kind == 0 ? 0 : kind == 1 ? by : kind == 2 ? by + in(-30, 40) : kind == 3 ? in(-3000, 3000) : rnd() & 1 ? 32767 : -32768);
  }
  memset(f + 2 * W, 0, (size_t)((4 * W + 127) & ~127) - 4 * W);
}
// How the vector code fetches a block of 32 pixels hangs on how far their steps lie apart: that it knows, and that every case was met.
static long met[2][5][9];                                // [radius - 1][rows apart, 4 or more][columns apart, 8 or more]
static void boxes(const uint8_t* flow, int y, const Img& c, int r) {
  static uint8_t room[sizeof(hvx::Spot) + 256];
  hvx::V* const box = (hvx::V*)(((uintptr_t)room + 127) & ~(uintptr_t)127);
  hvx::Spot* const spot = (hvx::Spot*)(box + 1);
  const int16_t* f = (const int16_t*)flow;
  for (int x0 = 0; x0 < c.w; x0 += 32) {
    int lo[2] = {1 << 20, 1 << 20}, hi[2] = {-(1 << 20), -(1 << 20)};
    for (int x = x0; x < x0 + 32 && x < c.w; x++) for (int a = 0; a < 2; a++) {
      const int at = a ? y : x, step = clampi(at + (flow ? ((f[2 * x + a] + 1) >> 1) >> 7 : 0) - r, -(2 * r + 2), a ? c.h : c.w) - at + r;
      if (step < lo[a]) lo[a] = step;
      if (step > hi[a]) hi[a] = step;
    }
    hvx::locate(flow, x0, y, c, r, 4 * (c.w - x0), hvx::lanes(), spot, box);
    const hvx::Box b((const int32_t*)box);
    const int dx = hi[0] - lo[0], dy = hi[1] - lo[1];
    checks++;
    if ((b.x0 != lo[0] || b.y0 != lo[1] || b.dx != dx || b.dy != dy) && failures++ < 20)
      printf("box at (%d, %d) of %d: %d %d + %d %d, not %d %d + %d %d\n", x0, y, c.w, b.x0, b.y0, b.dx, b.dy, lo[0], lo[1], dx, dy);
    met[r - 1][dy > 4 ? 4 : dy][dx > 8 ? 8 : dx]++;
    if (b.near()) {                                       // every pixel inside the window
      static int32_t more[32] __attribute__((aligned(128)));
      hvx::store(more, Q6_Vh_vsub_VhVh(spot->step, Q6_V_vsplat_R(b.corner())));
      int wrong = 0;
      for (int k = 0; k < 32 && x0 + k < c.w; k++) for (int a = 0; a < 2; a++) {
        const int at = a ? y : x0 + k, far = a ? more[k] >> 16 : (int16_t)more[k];
        const int step = clampi(at + (flow ? ((f[2 * (x0 + k) + a] + 1) >> 1) >> 7 : 0) - r, -(2 * r + 2), a ? c.h : c.w) - at + r;
        wrong += far < 0 || far > (a ? b.dy : b.dx) || step != (a ? b.y0 : b.x0) + far;
      }
      checks++;
      if (wrong && failures++ < 20) printf("window at (%d, %d) of %d: %d wrong\n", x0, y, c.w, wrong);
    }
  }
}
static void matching(int round) {
  static Matcher m;
  const int W = width(), H = in(1, 9), ps = plane_stride(W);
  const Img fixed = image(A, W, H, 4), moved = image(GATHER, W, H, 4);
  uint8_t* const scratch = GATHER + ROOM - 64 * 1024;
  const int k = 1 + round % 3;
  make_matcher(m, blob, k);
  if (k == M405 && alone && !m.plain && failures++ < 20) printf("405 is not plain\n");
  m.wide = make_wide(C + ROOM - WIDE, m);
  int16_t *f0 = (int16_t*)C, *f1 = (int16_t*)(C + 8192);
  motion(f0, W, in(0, 9)); motion(f1, W, in(0, 9));
  const uint8_t* flow[2] = {rnd() % 8 ? (uint8_t*)f0 : nullptr, rnd() % 8 ? (uint8_t*)f1 : nullptr};
  const int y = in(0, H - 1);
  for (int s = 0; s < m.nsearch; s++) boxes(flow[s], y, moved, m.r);
  compare("match_row", (size_t)4 * ps, k, W, [&](bool r) { (r ? ref::match_row : hvx::match_row)(m, moved, fixed, flow, y, OUT, ps, scratch); });
  make_matcher(m, blob, M427);
  m.wide = make_wide(C + ROOM - WIDE, m);
  const uint8_t* before[3] = {row(moved, y - 1), row(moved, y), row(moved, y + 1)};
  compare("still_row", (size_t)2 * ps, W, 0, [&](bool r) { (r ? ref::still_row : hvx::still_row)(m, before, row(fixed, y), fixed.ps, 2, W, OUT, ps); });
  const Img c = image(GATHER, W, H, 1);
  if (rnd() & 1) for (int j = 0; j < H; j++) for (int x = 0; x < 2 * W; x++) ((int16_t*)row(c, j))[x] = (int16_t)in(-3000, 3000);
  const int end = ((2 * W + 127) & ~127);
  compare("warp_row", (size_t)2 * W, W, 0, [&](bool r) { (r ? ref::warp_row : hvx::warp_row)(c, (uint8_t*)f0, y, (int16_t*)OUT, scratch); memset(OUT + 2 * W, 0, (size_t)(end - 2 * W)); });
}
static void results() {
  const int W = width();
  int16_t* const s = (int16_t*)A;
  noise(A, 8192, 0);
  if (rnd() & 1) for (int x = 0; x < 2 * W; x++) s[x] = (int16_t)in(-2100, 2100);
  noise(B, 256, 0);
  compare("mask_row", 8192, W, 0, [&](bool r) {
    (r ? ref::mask_row : hvx::mask_row)(B, A, W, (int16_t*)OUT, OUT + 4096);
    memset(OUT + 2 * W, 0, (size_t)(4096 - 2 * W)); memset(OUT + 4096 + W, 0, (size_t)(4096 - W)); });
  compare("half_row", 8192, W, 0, [&](bool r) { (r ? ref::half_row : hvx::half_row)(s, W, (uint16_t*)OUT); memset(OUT + 2 * W, 0, (size_t)(8192 - 2 * W)); });
  compare("halves_row", 8192, W, 0, [&](bool r) { (r ? ref::halves_row : hvx::halves_row)(s, W, (uint16_t*)OUT, (uint16_t*)(OUT + 4096));
    memset(OUT + 2 * W, 0, (size_t)(4096 - 2 * W)); memset(OUT + 4096 + 2 * W, 0, (size_t)(4096 - 2 * W)); });
}

int l4_kernels_test(int rounds, const char* file, uint8_t* memory) {
  A = memory; B = A + ROOM; C = B + ROOM; OUT = C + ROOM; GATHER = OUT + ROOM;
  bool real = false;
  if (file) {
    FILE* f = fopen(file, "rb");
    real = f && fread(&blob, sizeof blob, 1, f) == 1;
    if (f) fclose(f);
    if (!real) { printf("can't read %s\n", file); return 2; }
  }
  for (int k = 0; k < rounds; k++) {
    if (!real) random_blob();
    convolutions(k); halving(); doubling(); matching(k); results();
  }
  for (int r = 0; r < 2; r++) for (int dy = 0; dy < 5; dy++) for (int dx = 0; dx < 9; dx++)
    if (!met[r][dy][dx] && rounds >= 1000) { failures++; printf("no block of radius %d with steps %d columns and %d rows apart\n", r + 1, dx, dy); }
  printf("%d comparisons, %d differ\n", checks, failures);
  return failures != 0;
}
#ifndef L4_NO_MAIN
int main(int argc, char** argv) { return l4_kernels_test(argc > 1 ? atoi(argv[1]) : 2000, argc > 2 ? argv[2] : nullptr, L4_FAST_MEMORY); }
#endif
