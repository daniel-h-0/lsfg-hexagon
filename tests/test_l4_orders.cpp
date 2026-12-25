// SPDX-License-Identifier: GPL-3.0-or-later
// LSFG 4's graph (dsp/kernels/l4_pipe.h): every order of the blocks that the scheduler allows gives the same bytes. A row read before it is made,
// or after its place in a ring went to another, shows only when the workers happen to run so; here one thread takes the blocks in orders made to go
// wrong: at random, and by a random rank of the stages, which lets some wait as long as they can while others run ahead as far as the rings go.
// The graph with the matrix unit (plain C++ here, l4_hmx.h) has other stages and other images between them: it must give the same bytes too.
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#define L4K l4::ref                  // the portable kernels
#define private public               // (the lists of stages)
#include "l4_pipe.h"
#undef private
using namespace l4;

extern "C" int made_up_blob(void* to, uint32_t seed);   // l4_ref.cpp

namespace {
uint32_t seed = 1;
uint32_t rnd() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }

struct Side {                        // a graph with its memory and its outputs
  Pipe pipe; Io io = {}; std::vector<uint8_t> mem[3];
  uint8_t* room(int k, size_t n) { mem[k].assign(n + 4096, 0xA5); return (uint8_t*)(((uintptr_t)mem[k].data() + 2047) & ~(uintptr_t)2047); }
  uint8_t* out = nullptr; size_t outs = 0;
  bool open(int W, int H, int T, const Blob& b, size_t vtcm, bool unit, int way = 0) {
    pipe.first_way = way;
    if (!pipe.plan(W, H, T, &b, vtcm, unit)) return false;
    pipe.place(room(0, pipe.vtcm_bytes()), room(1, pipe.ddr_bytes()));
    const int w2 = half(W, 2), h2 = half(H, 2); const size_t fs = (size_t)pitch(w2, 4) * h2, hs = (size_t)pitch(w2, 2) * h2;
    outs = 4 * fs + 6 * hs + (size_t)pitch(half(W, 1), 1) * half(H, 1);
    uint8_t* o = out = room(2, outs);
    for (auto& p : io.flow) { p = o; o += fs; }
    for (auto& p : io.blend) { p = o; o += hs; }
    for (auto& p : io.moved) { p = o; o += hs; }
    io.mask = o;
    memset(out, 0, outs);            // (what lies between the rows is nobody's)
    return true;
  }
};

// a frame of p's blocks by one thread that holds up to T of them, as T workers do, and one of the matrix unit's
bool shuffled(Pipe& p, int T, int way) {
  Worker room[8]; for (int t = 0; t < T; t++) room[t].lay(p.works + p.work_bytes * (size_t)t, p.w_(1), p.w_(2));
  std::vector<int> rank((size_t)p.nst); for (int& r : rank) r = (int)(rnd() & 0xFFFF);
  int hand[9][2], held[NUNIT] = {};   // the vector blocks from 0 on, the matrix block last
  for (int left = p.blocks_run; left;) {
    int best = -1, n = 0;
    if (way == 2 && rnd() % 64 == 0) for (int& r : rank) r = (int)(rnd() & 0xFFFF);
    for (int i = 0; i < p.nst; i++) if (held[p.st[i].unit] < (p.st[i].unit == VECTOR ? T : 1) && p.open[p.turn[i].bit >> 5] >> (i & 31) & 1) { n++; if (best < 0 || (way ? rank[(size_t)i] > rank[(size_t)best] : rnd() % (uint32_t)n == 0)) best = i; }
    if (best >= 0) {
      const Unit u = p.st[best].unit; const int h = u == VECTOR ? held[u] : 8;
      hand[h][0] = best; hand[h][1] = p.take(best); held[u]++;
      continue;
    }
    const int all = held[VECTOR] + held[MATRIX];
    if (!all) return false;          // locked up
    int h = (int)(rnd() % (uint32_t)all); if (h == held[VECTOR]) h = 8;
    const int i = hand[h][0], b = hand[h][1];
    held[p.st[i].unit]--; if (h < 8) { hand[h][0] = hand[held[VECTOR]][0]; hand[h][1] = hand[held[VECTOR]][1]; }
    Stage& s = p.st[i]; const int y0 = b * s.block, y1 = y0 + s.block < s.H ? y0 + s.block : s.H;
    if (s.unit == MATRIX) p.run_unit(s, y0); else p.run(s, y0, y1, room[rnd() % (uint32_t)T]);
    p.finish(i, b); left--;
  }
  return true;
}

int test(const Blob& b, int W, int H, int T, int kb, int frames, bool unit = false, int way = 0) {
  static Side usual, other;
  if (!usual.open(W, H, T, b, (size_t)kb << 10, false) || !other.open(W, H, T, b, (size_t)kb << 10, unit, way)) { printf("%dx%d: no plan\n", W, H); return 1; }
  const int n = usual.pipe.level_count(); size_t at[MAX_LEVELS], mips = 0; int sx = 0, sy = 0, bad = 0;
  for (int L = 0; L < n; L++) { at[L] = mips; mips += (size_t)pitch(half(W, L), 4) * half(H, L); }
  std::vector<uint8_t> pictures(mips + 128); uint8_t* in = (uint8_t*)(((uintptr_t)pictures.data() + 127) & ~(uintptr_t)127);
  for (int L = 0; L < n; L++) usual.io.mip[L] = other.io.mip[L] = in + at[L];
  for (int f = 0; f <= frames; f++) {   // a pattern that moves anywhere, and noise, so that the matching reads near and far rows
    const uint32_t noise = 1 + rnd() % 60; sx += (int)(rnd() % 13) - 6; sy += (int)(rnd() % 13) - 6;
    for (int L = 0; L < n; L++) for (int y = 0; y < half(H, L); y++) for (int x = 0; x < half(W, L); x++) for (int c = 0; c < 4; c++) {
      const int u = (x << L) + sx, v = (y << L) + sy;
      in[at[L] + (size_t)y * pitch(half(W, L), 4) + 4 * (size_t)x + (size_t)c] = (uint8_t)(((u / 7 * 37) ^ (v / 5 * 91)) + (u * v >> 6) + c * 20 + (int)(rnd() % noise));
    }
    usual.pipe.begin(usual.io, f == 0); usual.pipe.work(0); other.pipe.begin(other.io, f == 0);
    const bool all = shuffled(other.pipe, T, f % 3);
    if (!usual.pipe.end() || !all || !other.pipe.end()) { printf("%dx%d, frame %d: did not end\n", W, H, f); return 1; }
    bad += memcmp(usual.out, other.out, usual.outs) != 0;
  }
  printf("%dx%d, %d workers%s, %zu of %d KB of VTCM: %d of %d orders with other bytes\n", W, H, T, unit ? " and the matrix unit" : "", other.pipe.vtcm_bytes() >> 10, kb, bad, frames + 1);
  return bad;
}
}  // namespace

int main() {
  static Blob b; int bad = 0;
  made_up_blob(&b, 11);
  bad += test(b, 128, 400, 4, 8192, 9);    // four levels, tall: the rings go round
  bad += test(b, 128, 400, 4, 2048, 9);
  bad += test(b, 400, 128, 3, 2048, 9);
  bad += test(b, 101, 75, 6, 8192, 18);
  bad += test(b, 64, 64, 2, 8192, 18);
  for (int way = 0; way < Pipe::NWAYS; way++) bad += test(b, way & 1 ? 400 : 128, way & 1 ? 128 : 400, 3 + (way & 1), 8192, 5, true, way);
  bad += test(b, 101, 75, 6, 8192, 18, true);
  bad += test(b, 64, 64, 2, 8192, 18, true);
  bad += test(b, 258, 146, 4, 8192, 6, true);   // rows of whole vectors
  return bad != 0;
}
