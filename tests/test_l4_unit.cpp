// SPDX-License-Identifier: GPL-3.0-or-later
// LSFG 4's convolutions on the matrix unit (dsp/kernels/l4_hmx.h, whose unit is plain C++ here), each against its definition in l4_spec.h: random
// weights and scales, sizes, pictures and places, block by block through rings that wrap. The whole graph with them is in test_l4_orders.cpp.
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include "l4_hmx.h"
using namespace l4;

namespace {
uint32_t seed = 7;
uint32_t rnd() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }
int in(int a, int b) { return a + (int)(rnd() % (uint32_t)(b - a + 1)); }
long compared, wrong;

struct Room {                        // memory at multiples of 2 KB, given out from the start
  std::vector<uint8_t> mem; uint8_t* at = nullptr;
  uint8_t* take(size_t n, int fill) { uint8_t* p = at; at += (n + 2047) & ~(size_t)2047; memset(p, fill, n); return p; }
  void open(size_t n) { mem.resize(n + 2048); at = (uint8_t*)(((uintptr_t)mem.data() + 2047) & ~(uintptr_t)2047); }
};

Img plain(Room& r, int w, int h, int planes) {     // with two rows of zeros above and below
  Img m; m.w = w; m.h = m.ring = h; m.planes = planes; m.ps = plane_stride(w); m.rs = planes * m.ps;
  m.p = r.take((size_t)(h + 4) * m.rs + MARGIN, 0) + 2 * m.rs + MARGIN;
  return m;
}

void layer_test(const Blob& blob, int k) {
  static Layer l; static hmx::UnitLayer u; static Room room;
  room.open(12u << 20);
  if (!make_layer(l, blob, k)) { printf("layer %d refused\n", k); wrong++; return; }
  const int t = k == C416 || k == C417 || k == C418 ? 2 : 1, down = l.s2 ? in(0, 2) : in(1, 2), top = down + in(0, 3), top2 = in(top > 4 ? top - 4 : 0, top);
  const size_t bytes = hmx::make_unit(u, l, t, down, top - top2, nullptr);
  if (!bytes) { printf("layer %d: the unit does not take it\n", k); wrong++; return; }
  hmx::make_unit(u, l, t, down, top - top2, room.take(bytes, 0));
  uint8_t* const none = room.take(256, 0);
  const int W = in(1, 5) == 1 ? in(100, 150) : in(2, 70), H = in(2, 26), s = u.s, w = (W + t - 1) / t, h = (H + t - 1) / t, stride = l.s2 ? 2 : 1;   // the output; a phase of it
  const int IW = stride * W - (stride == 2 && rnd() & 1), IH = stride * H - (stride == 2 && rnd() & 1), groups = l.planes + l.fold;
  const Img src = plain(room, IW, IH, groups), more = plain(room, W, H, l.extra || k == C418 ? 2 : 4), want = plain(room, W, H, 4);
  const int kind = in(0, 2);
  for (const Img* m : {&src, &more}) for (int y = 0; y < m->h; y++) for (int g = 0; g < m->planes; g++) for (int i = 0; i < 4 * m->w; i++)
    row(*m, y)[g * m->ps + i] = m == &src && g >= l.planes && i & 3 ? 0 : (uint8_t)(kind == 2 ? 255 : kind == 1 ? (rnd() & 1) * 255 : rnd());

  const int ps = plane_stride(IW);       // the definition's rows, stride 2 from dealt ones
  uint8_t* const dealt = room.take((size_t)33 * ps + MARGIN, 0) + MARGIN;
  for (int y = 0; y < H; y++) {
    const uint8_t* p[MAX_PTRS]; int c = 0;
    uint8_t* d = dealt;
    auto from = [&](int dy, int g) { return src.p + (ptrdiff_t)(stride * y + dy) * src.rs + g * src.ps; };
    for (int dy = -1; dy < 2; dy++) for (int g = 0; g < l.planes; g++) {
      if (stride == 1) { p[c++] = from(dy, g); continue; }
      ref::deal_row(from(dy, g), IW, d, d + ps); p[c++] = d; p[c++] = d + ps; d += 2 * ps;
    }
    for (int dy = -1; l.fold && dy < 2; dy++, d += 3 * ps) { ref::deal_row(from(dy, l.planes), IW, d, d + ps); ref::fold_row(d, d + ps, W, d + 2 * ps); p[c++] = d + 2 * ps; }
    for (int g = 0; g < l.extra; g++) p[c++] = row(more, y) + g * more.ps;
    if (!u.pairs) { ref::conv_u8(l, p, row(want, y), want.ps, W, k == C418 ? row(more, y) : nullptr, more.ps, nullptr, 0); continue; }
    const uint8_t* taps[MAX_TAPS]; tap_pointers(l, p, taps);                                       // pairs: the sums shifted, vectors would do the rest
    for (int x = 0; x < W; x++) for (int o = 0; o < 2; o++) ((int16_t*)row(want, y))[2 * x + o] = (int16_t)(ref::layer_sum(l, taps, o < l.cout ? o : 0, x) >> l.q[0]);
  }

  const int block = 1 << in(2, 4), all = (h + top + block - 1) / block, some = rnd() % 3 == 0 ? all : in(2, 4), blocks = some < all ? some : all;
  auto sheet = [&](int planes, int top_) {
    auto lay = [&](uint8_t* mem) { return hmx::make_sheet(mem, w, h, planes, block, blocks, top_, 3); };
    const Img m = lay(room.take(hmx::sheet_bytes(lay(none), 3), 0x5A));
    hmx::wipe_guards(m, none);
    return m;
  };
  hmx::Pass q; q.u = &u; q.in = sheet(groups * s * s, top - down); q.second = sheet(more.planes * t * t, top2); q.out = sheet(u.groups * t * t, top);
  for (int f = 0; f < t * t; f++) {
    q.rows[f] = (H - f / t + t - 1) / t;
    uint8_t* const m = room.take(hmx::mask_bytes(q.rows[f], block, q.out.rs), 0);
    hmx::make_mask(m, (W - f % t + t - 1) / t, q.rows[f], block, q.out.rs); q.mask[f] = m;
  }
  auto fill = [&](const Img& to, const Img& a, int phases, int per, int y0) {                         // block y0's rows, what lies past the picture zero
    for (int y = y0; y < y0 + block; y++) for (int f = 0; f < phases * phases; f++) for (int g = 0; g < per; g++) {
      uint8_t* const d = hmx::sheet_row(to, y) + (f * per + g) * to.ps;
      const int Y = phases * (y - to.top) + f / phases;
      memset(d - MARGIN, 0, (size_t)to.rs);
      if (y >= to.top && Y < a.h) for (int x = 0; phases * x + f % phases < a.w; x++) memcpy(d + 4 * x, row(a, Y) + g * a.ps + 4 * (phases * x + f % phases), 4);
    }
  };
  int bad = 0;
  for (int y0 = 0; y0 < all * block; y0 += block) {
    fill(q.in, src, s, groups, y0);
    if (l.extra || k == C418) fill(q.second, more, t, l.extra ? 2 : more.planes, y0);
    hmx::conv_block(q, y0, block, none); hmx::settle();
    for (int y = y0; y < y0 + block; y++) for (int f = 0; f < t * t; f++) for (int g = 0; g < u.groups; g++) {
      const uint8_t* const d = hmx::sheet_row(q.out, y) - MARGIN + (f * u.groups + g) * q.out.ps;
      const int Y = t * (y - top) + f / t;
      for (int i = 0; i < q.out.rs; i++) {                                                             // zeros all around
        const int X = t * ((i - MARGIN) >> 2) + f % t;
        const bool inside = i >= MARGIN && X < W && y >= top && Y < H;
        if (u.pairs && (!inside || (i & 3) >= 2 * l.cout)) continue;
        compared++;
        bad += d[i] != (inside ? row(want, Y)[g * want.ps + 4 * X + (i & 3)] : 0);
      }
    }
  }
  if (bad) printf("layer %d, %dx%d, blocks of %d, %d of %d kept, image from row %d on, input %d above: %d bytes differ\n", k, W, H, block, blocks, all, top, down, bad);
  wrong += bad;
}
}  // namespace

int main(int argc, char** argv) {
  static Blob blob;
  for (int round = 0; round < (argc > 1 ? atoi(argv[1]) : 60); round++) {
    const int size = in(0, 2);           // small weights, any, the largest
    for (int k = 0; k < NCONV; k++) {
      ConvParams& c = blob.conv[k];
      c.cout = CONV_SHAPE[k].cout; c.R = c.cout > 2 ? in(3, 6) : in(7, 10);
      for (int i = 0; i < 16 * 36; i++) for (int j = 0; j < 4; j++) ((int8_t*)(c.w + i))[j] = (int8_t)(size == 0 ? in(-20, 20) : size == 1 ? in(-127, 127) : rnd() & 1 ? 127 : -127);
      for (int o = 0; o < 16; o++) { c.bias[o] = in(-300000, 300000); c.M[o] = in(1 << 28, 0x7FFFFFFF); }
    }
    for (auto& w : blob.w420) for (int8_t& v : w) v = (int8_t)in(-127, 127);
    for (int k = 0; k < NCONV; k++) if (k != C428) layer_test(blob, k);                                 // (428 has a part of its own, from the menu state)
  }
  printf("%ld bytes of the matrix unit's convolutions compared, %ld differ\n", compared, wrong);
  return wrong != 0 || !compared;
}
