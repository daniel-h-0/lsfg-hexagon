// SPDX-License-Identifier: GPL-3.0-or-later
// LSFG 4's analysis of one game frame as a graph of row streams. Every pass is a stage that makes its image a few rows at a
// time, as soon as the rows it reads are there; between two passes lie rings of a few rows in VTCM, not whole images. The
// workers all run work(): claim the first block of rows in the list that is ready, make it, tell the others.
//
// Rings are kept once for each kind of chain (features, flow A forwards, ...) and used level after level, coarse to fine.
// L4K is the kernels' namespace: l4::hvx, or l4::ref for the plain C++ ones; the results are the same bytes.
#pragma once
#include <stdlib.h>

#include "l4_spec.h"
#ifndef L4K
#include "l4_hvx.h"
#define L4K l4::hvx
#endif

namespace l4 {

enum Kind : uint8_t { K416, K417, K418, K419, K420, K421, K427, KKEEP, K428, K429, K430, K431, KMATCH, KCONV, KFLOW, KBLEND, K403, NKIND };
enum Chain : uint8_t { CHF, CHU, CHA, CHB = CHA + 2, CHC = CHB + 2, CHD = CHC + 2, NCHAIN };   // + the direction

struct Need { int16_t stage; int8_t mul, shift, add; };          // rows below (y1 * mul >> shift) + add of that stage (or all)
struct Reader { int16_t stage; int8_t mul, shift, sub; int16_t ring; };   // rows from w on still read mine from (w * mul >> shift) - sub on
struct Stage {
  Kind kind; Chain chain; uint8_t level, dir;
  bool on;
  int16_t H, block, nblock, layer;
  int nneed, nreader;
  Need need[6];
  Reader reader[4];
  Img in, out, aux;
  volatile int next, done;                                        // blocks claimed; blocks finished with none missing before
  volatile uint8_t fin[2052];
};

constexpr int MAX_STAGES = 6 * MAX_LEVELS + 6 + 2 * (6 * MAX_LEVELS + 6 * B_LEVELS + 5 * MAX_LEVELS) + 1;
constexpr int ALL = 127;
constexpr int MOST_ROWS = 16;        // in a block of a convolution or a match
constexpr int NSLOT = 19;            // the kinds up to 431, 403, then A's matching and its other passes, B's, C's

struct Io {                          // one frame's buffers. Row pitches: 128-byte multiples, at least the row
  const uint8_t* mip[MAX_LEVELS];    // the pyramid, RGBA8, S(level): pitch 4 w rounded up
  uint8_t* flow[4];                  // A forwards, A backwards, B forwards, B backwards: two half floats a pixel, S(2)
  uint8_t* blend[4];                 // C's first values forwards, backwards; second values forwards, backwards: half floats, S(2)
  uint8_t* moved[2];                 // 403's two images: half floats, S(2)
  uint8_t* mask;                     // the menu mask: bytes, S(1)
};
inline int pitch(int w, int bytes) { return (w * bytes + 127) & ~127; }

struct Worker;                       // a worker's buffers, below

class Pipe {
 public:
  // Sizes only: false for a flow size this cannot take. After it: vtcm_bytes(), ddr_bytes().
  bool plan(int w, int h, int threads, const Blob* b, size_t vtcm_most);
  size_t vtcm_bytes() const { return vneed; }
  size_t ddr_bytes() const { return dneed; }
  void place(uint8_t* vtcm, uint8_t* ddr);                        // both 128-byte aligned; clears what must be zero
  void begin(const Io& io, bool reset);                           // before the workers' work()
  void work(int worker);                                          // every worker once a frame
  bool end();                                                     // after them: false if the graph stopped
  bool generated() const { return gen; }                          // whether flow and blend values were made (there was a frame before)
  int level_count() const { return n; }
  uint64_t (*ticks)() = nullptr;                                  // a clock for the counts below, and for giving up
  uint64_t patience = 0;                                          // ticks without any block finished before work() gives up
  uint64_t spent[8][NSLOT] = {};                                  // [worker][slot()]
  int blocks_run = 0;
  static int slot(const Stage& s) { return s.kind < KMATCH ? s.kind : s.kind == K403 ? 12 : 13 + (s.kind != KMATCH) + 2 * ((s.chain - CHA) / 2); }

 private:
  friend struct Worker;
  int W = 0, H = 0, n = 0, T = 0;
  const Blob* blob = nullptr;
  Layer layer[NCONV];
  Matcher matcher[NMATCH];
  UpX up[MAX_LEVELS], up431;         // S(level + 2) from S(level + 3); the menus' S(1) from S(2)
  const int32_t *upy[MAX_LEVELS], *upy431;   // the same for the rows -1 .. S: up_position's source row x 256 + its fraction
  int32_t places[8256];              // (S(1) + S(2) + S(3) + ... of 8192 rows, and two more each)
  Stage st[MAX_STAGES];
  int nst = 0;
  Img feat[2][MAX_LEVELS], flow[4][MAX_LEVELS], blend[2][MAX_LEVELS];
  Img kept, state;                   // the features and the state the menu detection keeps, in place from frame to frame
  int least = 4;                     // rows in a block of level 0
  int cur = 0, held = 0;
  bool gen = false, kept_in_vtcm = false;
  Io io;
  uint8_t* zero = nullptr;
  alignas(128) uint8_t table[256];   // the sigmoid
  size_t vneed = 0, dneed = 0, work_bytes = 0, vclear = 0;
  uint8_t *vbase = nullptr, *dbase = nullptr, *works = nullptr;
  volatile int stop = 0, finished = 0;

  int w_(int k) const { return half(W, k); }
  int h_(int k) const { return half(H, k); }
  bool build(uint8_t* v, uint8_t* d, bool kept_in);
  int add(Kind k, Chain c, int level, int dir, int rows, int block);
  void need(int s, int on, int mul, int shift, int add_) { st[s].need[st[s].nneed++] = {(int16_t)on, (int8_t)mul, (int8_t)shift, (int8_t)add_}; }
  void reads(int s, int from, int mul, int shift, int sub, int ring) { st[from].reader[st[from].nreader++] = {(int16_t)s, (int8_t)mul, (int8_t)shift, (int8_t)sub, (int16_t)ring}; }
  int rows_done(const Stage& s) const { const int r = __atomic_load_n(&s.done, __ATOMIC_ACQUIRE) * s.block; return r < s.H ? r : s.H; }
  bool ready(const Stage& s, int b) const;
  int claim(int* block);
  void finish(Stage& s, int b);
  bool dry_run();
  const uint8_t* at(const Img& m, int y) const { return (unsigned)y < (unsigned)m.h ? row(m, y) : zero; }
  void run(Stage& s, int y0, int y1, Worker& k);
  void enlarged(const Img& src, int place, const UpX& u, bool rim, uint8_t* out, int ps) const;
  void coarse_pairs(const Img& src, int place, const UpX& u, int shift, uint8_t* out, int ps) const;
};

// ---- a worker's buffers (VTCM) ---------------------------------------------------------------------------------------------
constexpr int GATHER_BYTES = 52 * 1024;  // match_row's scratch
struct Worker {
  Img line, pairs, deal2, roll, rim; // a row in its natural layout; two rows of 16-bit pairs; one plane dealt; three rows each
  uint8_t* gather;
  int32_t* sums; int step;           // 428's part from the menu state
  int16_t* vals;                     // a row of 16-bit values
  static Img img(uint8_t*& p, int w, int h, int planes) {
    Img m; m.w = w; m.h = h; m.ring = h; m.planes = planes; m.ps = plane_stride(w); m.rs = planes * m.ps; m.p = p + MARGIN;
    p += (size_t)h * m.rs + MARGIN;
    return m;
  }
  size_t lay(uint8_t* base, int w1, int w2) {
    uint8_t* p = base;
    gather = p; p += GATHER_BYTES;
    const int wide = w1 > 2 * w2 ? w1 : 2 * w2;                  // two planes at S(1) or four at S(2)
    line = img(p, wide, 1, 3);
    pairs = img(p, w1, 3, 1);
    deal2 = img(p, w2, 1, 2);
    roll = img(p, wide, 3, 3);
    rim = img(p, w1, 3, 2); rim.rs += MARGIN; p += 3 * MARGIN;   // (with pixels in their margins: no two rows share one)
    step = (w2 + 31) & ~31;
    sums = (int32_t*)p; p += 8 * 4 * step;
    vals = (int16_t*)p; p += (2 * w1 + 127) & ~127;
    return (size_t)(p - base);
  }
};

// ---- the graph -------------------------------------------------------------------------------------------------------------
inline int Pipe::add(Kind k, Chain c, int level, int dir, int rows, int block) {
  Stage& s = st[nst];
  memset((void*)&s, 0, sizeof s);
  s.kind = k; s.chain = c; s.level = (uint8_t)level; s.dir = (uint8_t)dir; s.H = (int16_t)rows; s.block = (int16_t)block;
  s.nblock = (int16_t)((rows + block - 1) / block);
  return nst++;
}

namespace pipe_detail {
struct Arena {
  uint8_t* base; size_t used;
  uint8_t* take(size_t bytes) { uint8_t* p = base + used; used += (bytes + 127) & ~(size_t)127; return p; }
};
inline Img image(Arena& a, int w, int h, int planes, int ring, int zeros) {
  Img m; m.w = w; m.h = h; m.planes = planes; m.ps = plane_stride(w); m.rs = planes * m.ps; m.ring = ring < h ? ring : h;
  if (m.ring < h) m.per = (uint32_t)((((uint64_t)1 << 32) + (uint64_t)m.ring - 1) / (uint64_t)m.ring);
  m.p = a.take((size_t)(m.ring + 2 * zeros) * m.rs + MARGIN) + (size_t)zeros * m.rs + MARGIN;
  return m;
}
}  // namespace pipe_detail

// Everything's place, and the stages in the order the workers look for work: what the finer levels wait for first, and in a
// chain the late passes before the early ones, so that rings empty. Runs once to count bytes and once with the real addresses.
inline bool Pipe::build(uint8_t* v, uint8_t* d, bool kept_in) {
  using namespace pipe_detail;
  Arena va = {v, 0}, da = {d, 0};
  nst = 0;
  for (int f = 0; f < 2; f++) for (int L = 0; L < n; L++) feat[f][L] = image(va, w_(L + 2), h_(L + 2), 4, h_(L + 2), MROWS);
  for (int f = 0; f < 4; f++) for (int L = 0; L < n; L++) if (f < 2 || L < B_LEVELS) flow[f][L] = image(va, w_(L + 2), h_(L + 2), 1, h_(L + 2), 0);
  for (int f = 0; f < 2; f++) for (int L = 0; L < n; L++) blend[f][L] = image(va, w_(L + 2), h_(L + 2), 1, h_(L + 2), L ? 0 : 3);
  bool ok = true;
  auto table = [&](UpX& t, int S, int from) { uint8_t* m = va.take(up_bytes_of_table(S)); ok = make_up(t, v ? m : nullptr, S, from) && ok; };
  for (int L = 0; L < n; L++) table(up[L], w_(L + 2), w_(L + 3));
  table(up431, w_(1), w_(2));
  auto wide = [&](auto& l) { uint8_t* m = va.take((size_t)l.cout * 256); l.wide = v ? make_wide(m, l.bias, l.M, l.cout) : nullptr; };
  for (Layer& l : layer) wide(l);
  for (Matcher& m : matcher) wide(m);
  { const int a = 3 * plane_stride(w_(1)), b = 8 * plane_stride(w_(2)); zero = va.take((size_t)(a > b ? a : b) + 2 * MARGIN) + MARGIN; }
  Arena& ka = kept_in ? va : da;
  kept = image(ka, w_(1), h_(1), 2, h_(1), 0);
  state.w = w_(1); state.h = state.ring = h_(1); state.planes = 1; state.ps = state.rs = MARGIN + pitch(w_(1), 2);
  state.p = ka.take((size_t)state.h * state.rs + MARGIN) + MARGIN;
  vclear = va.used;

  // one ring region for each kind of chain, big enough for level 0 in blocks of `least` rows; coarser levels take bigger blocks
  size_t room[NCHAIN] = {}, used[NCHAIN] = {}, start[NCHAIN] = {};
  auto fits = [&](Chain c, int L, int b, bool set) {              // the bytes of a chain's rings at level L
    auto bytes = [](int w, int h, int planes, int rows) { return (size_t)(rows < h ? rows : h) * planes * plane_stride(w) + MARGIN; };
    const int w1 = w_(L + 1), h1 = h_(L + 1), w2 = w_(L + 2), h2 = h_(L + 2), w3 = w_(L + 3), h3 = h_(L + 3);
    size_t t = 0;
    auto r = [&](int w, int h, int planes, int rows) { t += (bytes(w, h, planes, rows) + 127) & ~(size_t)127; };
    if (c == CHF) { r(w1, h1, 2, 4 * b); r(w1, h1, 2, 3 * b + 2); r(w2, h1, 4, 6 * b); r(w2, h2, 4, 3 * b + 2); r(w2, h2, 4, 3 * b + 2); if (!L) r(w1, h1, 2, 4 * b); }
    else if (c == CHU) { r(w2, h1, 4, 5 * b); for (int k = 0; k < 3; k++) r(w2, h2, 2, 3 * b + 4); }
    else { const bool C = c >= CHC; r(w3, h2, C ? 4 : c >= CHB ? 8 : 5, 5 * b); for (int k = 0; k < (c < CHB ? 4 : 3); k++) r(w3, h3, C ? 2 : 4, 3 * b + 4); }
    if (set) room[c] = t;
    return t;
  };
  for (int c = 0; c < CHD; c++) { start[c] = va.used; va.take(fits((Chain)c, 0, least, true)); }
  int block[NCHAIN][MAX_LEVELS];
  for (int c = 0; c < CHD; c++) for (int L = 0; L < n; L++) {
    int b = least;
    while (b < MOST_ROWS && L && fits((Chain)c, L, b + 4, false) <= room[c]) b += 4;
    block[c][L] = b;
  }
  auto ring = [&](Chain c, int w, int h, int planes, int rows) {
    Arena a = {v + start[c], used[c]};
    const Img m = image(a, w, h, planes, rows, 0);
    used[c] = a.used;
    return m;
  };

  int f421[MAX_LEVELS], f418 = -1, a410[2][MAX_LEVELS + 1], b415[2][MAX_LEVELS + 1], c426[2][MAX_LEVELS + 1], k403 = -1;
  for (int k = 0; k < 2; k++) a410[k][n] = c426[k][n] = b415[k][n < B_LEVELS ? n : B_LEVELS] = -1;
  k403 = add(K403, CHD, 0, 0, h_(2), 8);
  for (int L = n - 1; L >= 0; L--) {
    const int w1 = w_(L + 1), h1 = h_(L + 1), w2 = w_(L + 2), h2 = h_(L + 2), w3 = w_(L + 3), h3 = h_(L + 3);
    // the stages' numbers first (the list's order), then what connects them
    int c_[2][5], b_[2][5], a_[2][6], f_[6];
    for (int k = 0; k < 2; k++) { const int b = block[CHC + k][L]; const Chain c = (Chain)(CHC + k);
      c_[k][4] = add(KBLEND, c, L, k, h2, 2 * b);
      for (int i = 3; i > 0; i--) c_[k][i] = add(KCONV, c, L, k, h3, b);
      c_[k][0] = add(KMATCH, c, L, k, h2, b); }
    for (int f = 0; f < 2; f++) for (int k = 0; k < 2; k++) {
      if (f && L >= B_LEVELS) continue;
      const Chain c = (Chain)((f ? CHB : CHA) + k); const int b = block[c][L]; int* q = f ? b_[k] : a_[k];
      q[5 - f] = add(KFLOW, c, L, k, h2, 2 * b);
      for (int i = 4 - f; i > 0; i--) q[i] = add(KCONV, c, L, k, h3, b);
      q[0] = add(KMATCH, c, L, k, h2, b); }
    const int fb = block[CHF][L];
    for (int i = 5; i >= 0; i--) f_[i] = add((Kind)(K416 + i), CHF, L, 0, i < 3 ? h1 : h2, fb);
    f421[L] = f_[5];

    used[CHF] = 0;
    static const int16_t flayer[6] = {C416, C417, C418, C419, C420, C421};
    for (int i = 0; i < 6; i++) st[f_[i]].layer = flayer[i];
    if (L + 1 < n) need(f_[0], f421[L + 1], 0, 0, ALL);          // the level above has left the rings
    const Img ia = ring(CHF, w1, h1, 2, 4 * fb), ib = ring(CHF, w1, h1, 2, 3 * fb + 2), iu = ring(CHF, w2, h1, 4, 6 * fb),
              ic = ring(CHF, w2, h2, 4, 3 * fb + 2), id = ring(CHF, w2, h2, 4, 3 * fb + 2);
    st[f_[0]].out = ia; st[f_[1]].in = ia; st[f_[1]].out = ib; st[f_[2]].in = ib; st[f_[2]].aux = ia; st[f_[2]].out = iu;
    st[f_[3]].in = iu; st[f_[3]].out = ic; st[f_[4]].in = ic; st[f_[4]].aux = iu; st[f_[4]].out = id; st[f_[5]].in = id;
    need(f_[1], f_[0], 1, 0, 1); reads(f_[1], f_[0], 1, 0, 1, ia.ring);
    need(f_[2], f_[1], 1, 0, 1); reads(f_[2], f_[1], 1, 0, 1, ib.ring);
    need(f_[2], f_[0], 1, 0, 0); reads(f_[2], f_[0], 1, 0, 0, ia.ring);
    need(f_[3], f_[2], 2, 0, 0); reads(f_[3], f_[2], 2, 0, 1, iu.ring);
    need(f_[4], f_[3], 1, 0, 1); reads(f_[4], f_[3], 1, 0, 1, ic.ring);
    need(f_[4], f_[2], 2, 0, 0); reads(f_[4], f_[2], 2, 0, 0, iu.ring);
    need(f_[5], f_[4], 1, 0, 1); reads(f_[5], f_[4], 1, 0, 1, id.ring);

    for (int f = 0; f < 3; f++) for (int k = 0; k < 2; k++) {     // A, B, C
      if (f == 1 && L >= B_LEVELS) continue;
      const Chain c = (Chain)(CHA + 2 * f + k);
      const int b = block[c][L], nc = f == 0 ? 4 : 3, planes = f == 2 ? 2 : 4;
      const int* q = f == 0 ? a_[k] : f == 1 ? b_[k] : c_[k];
      int* above = f == 0 ? a410[k] : f == 1 ? b415[k] : c426[k];
      static const int16_t first[3] = {C406, C412, C423};
      used[c] = 0;
      Img m = ring(c, w3, h2, f == 0 ? 5 : f == 1 ? 8 : 4, 5 * b);
      st[q[0]].out = m;
      need(q[0], f421[L], k ? 0 : 1, 0, k ? ALL : 0);             // backwards searches the new frame: all of it first
      if (above[L + 1] >= 0) need(q[0], above[L + 1], 0, 0, ALL);
      if (f == 2) { need(q[0], a_[k][5], 1, 0, 0); if (L < B_LEVELS) need(q[0], b_[k][4], 1, 0, 0); }
      for (int i = 1; i <= nc; i++) {
        Stage& s = st[q[i]];
        s.in = m; s.layer = (int16_t)(first[f] + i - 1);
        need(q[i], q[i - 1], i == 1 ? 2 : 1, 0, i == 1 ? 0 : 1); reads(q[i], q[i - 1], i == 1 ? 2 : 1, 0, 1, m.ring);
        s.out = m = ring(c, w3, h3, planes, 3 * b + 4);
      }
      Stage& s = st[q[nc + 1]];
      s.in = m; s.layer = (int16_t)(first[f] + nc);
      need(q[nc + 1], q[nc], 1, 1, 2); reads(q[nc + 1], q[nc], 1, 1, 2, m.ring);
      s.out = f == 2 ? blend[k][L] : flow[2 * f + k][L];
      above[L] = q[nc + 1];
    }

    if (L == 0) {
      f418 = f_[2];
      const Img un = ring(CHF, w1, h1, 2, 4 * fb);
      const int b = block[CHU][0];
      int u[6];
      u[5] = add(K431, CHU, 0, 0, h1, 2 * b);
      for (int i = 4; i > 1; i--) u[i] = add((Kind)(K428 + i - 2), CHU, 0, 0, h2, b);
      u[1] = add(KKEEP, CHU, 0, 0, h1, b);
      u[0] = add(K427, CHU, 0, 0, h1, b);
      used[CHU] = 0;
      Img m = ring(CHU, w2, h1, 4, 5 * b);
      st[u[0]].in = un; st[u[0]].out = m; st[u[1]].in = un;
      need(u[0], f418, 1, 0, 0); reads(u[0], f418, 1, 0, 0, un.ring);
      need(u[1], u[0], 1, 0, 1); reads(u[1], f418, 1, 0, 0, un.ring);
      static const int16_t layers[3] = {C428, C429, C430};
      for (int i = 2; i < 5; i++) {
        const int from = i == 2 ? u[0] : u[i - 1];
        st[u[i]].in = m; st[u[i]].layer = layers[i - 2];
        need(u[i], from, i == 2 ? 2 : 1, 0, i == 2 ? 0 : 1); reads(u[i], from, i == 2 ? 2 : 1, 0, 1, m.ring);
        st[u[i]].out = m = ring(CHU, w2, h2, 2, 3 * b + 4);
      }
      // 431 writes the state 428 reads: its rows y need 428's up to y / 2 + 3, which leave the state's rows up to y + 5 alone
      st[u[5]].in = m; st[u[5]].layer = C431;
      need(u[5], u[4], 1, 1, 2); reads(u[5], u[4], 1, 1, 2, m.ring);
    }
  }
  for (int k = 0; k < 2; k++) need(k403, c426[k][0], 0, 0, ALL);
  works = va.take(work_bytes * (size_t)T);
  vneed = va.used; dneed = da.used;
  return ok;
}

inline bool Pipe::plan(int w, int h, int threads, const Blob* b, size_t vtcm_most) {
  if (w < 32 || h < 32 || w > 8192 || h > 8192 || threads < 1 || threads > 8) return false;
  W = w; H = h; T = threads; blob = b; n = levels(w, h);
  int32_t* t = places;
  auto rows = [&](int S, int s) { const int32_t* const at = t + 1; for (int y = -1; y <= S; y++) { int v; const int a = up_position(y, S, s, &v); *t++ = a * 256 + v; } return at; };
  for (int L = 0; L < n; L++) upy[L] = rows(h_(L + 2), h_(L + 3));
  upy431 = rows(h_(1), h_(2));
  for (int k = 0; k < NCONV; k++) make_layer(layer[k], *b, k);
  for (int k = 0; k < NMATCH; k++) make_matcher(matcher[k], *b, k);
  Worker k;
  work_bytes = k.lay(nullptr, w_(1), w_(2));
  // Every block starts with another pass's code and data in the first-level caches: eight rows at a time where there is room, else four.
  for (least = 8;; least -= 4) {
    if (!build(nullptr, nullptr, true)) return false;
    kept_in_vtcm = vneed <= vtcm_most;
    if (kept_in_vtcm || least == 4) break;
  }
  if (!kept_in_vtcm) build(nullptr, nullptr, false);
  if (vneed > vtcm_most || feat[0][0].rs > 32767) return false;
  return dry_run();
}

inline void Pipe::place(uint8_t* vtcm, uint8_t* ddr) {
  vbase = vtcm; dbase = ddr;
  memset(vtcm, 0, vneed);
  build(vtcm, ddr, kept_in_vtcm);
  if (dneed) memset(ddr, 0, dneed);
  cur = 0; held = 0;
  for (int i = 0; i < 256; i++) {    // 255 / (1 + e^(-i / 32)), without a maths library
    double e = 1, t = 1; const double x = i / 32.0 / 16;
    for (int k = 1; k < 16; k++) { t *= x / k; e += t; }
    for (int k = 0; k < 4; k++) e *= e;
    table[i] = (uint8_t)(255 * e / (1 + e) + 0.5);
  }
}

inline void Pipe::begin(const Io& io_, bool reset) {
  if (reset && held) {               // the menu detection starts from nothing; the features need no clearing
    memset(kept.p - MARGIN, 0, (size_t)kept.h * kept.rs);
    memset(state.p - MARGIN, 0, (size_t)state.h * state.rs);
  }
  if (reset) held = 0;
  io = io_;
  cur ^= 1;
  gen = held > 0;
  stop = 0; finished = 0;
  for (int i = 0; i < nst; i++) {
    Stage& s = st[i];
    s.on = gen || s.chain < CHA;
    memset((void*)s.fin, 0, (size_t)s.nblock + 1);
    s.next = s.on ? 0 : s.nblock;
    s.done = s.next;
  }
  blocks_run = 0;
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
}
inline bool Pipe::end() {
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  bool ok = !stop;
  for (int i = 0; i < nst; i++) { ok = ok && st[i].done == st[i].nblock; if (st[i].on) blocks_run += st[i].nblock; }
  held = ok ? 1 : 0;
  if (!ok) { memset(kept.p - MARGIN, 0, (size_t)kept.h * kept.rs); memset(state.p - MARGIN, 0, (size_t)state.h * state.rs); }
  return ok;
}

// ---- who does what ---------------------------------------------------------------------------------------------------------
inline bool Pipe::ready(const Stage& s, int b) const {
  int y1 = (b + 1) * s.block;
  if (y1 > s.H) y1 = s.H;
  for (int i = 0; i < s.nneed; i++) {
    const Need& d = s.need[i]; const Stage& o = st[d.stage];
    int k = d.add == ALL ? o.H : ((y1 * d.mul) >> d.shift) + d.add;
    if (k > o.H) k = o.H;
    if (rows_done(o) < k) return false;
  }
  for (int i = 0; i < s.nreader; i++) {
    const Reader& r = s.reader[i]; const Stage& o = st[r.stage];
    if (y1 <= r.ring) continue;
    const int w = rows_done(o);
    if (w < o.H && y1 - r.ring > ((w * r.mul) >> r.shift) - r.sub) return false;
  }
  return true;
}
inline int Pipe::claim(int* block) {
  bool left = false;
  for (int i = 0; i < nst; i++) {
    Stage& s = st[i];
    int b = __atomic_load_n(&s.next, __ATOMIC_RELAXED);
    if (b >= s.nblock) continue;
    left = true;
    if (!ready(s, b)) continue;
    if (__atomic_compare_exchange_n(&s.next, &b, b + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) { *block = b; return i; }
    i--;                             // someone else took it: the stage's next block may be ready too
  }
  return left ? -1 : -2;
}
inline void Pipe::finish(Stage& s, int b) {
  __atomic_store_n(&s.fin[b], 1, __ATOMIC_RELEASE);
  __atomic_thread_fence(__ATOMIC_SEQ_CST);                        // of two that finish neighbours at once, one sees both
  int d = __atomic_load_n(&s.done, __ATOMIC_ACQUIRE);
  while (d < s.nblock && __atomic_load_n(&s.fin[d], __ATOMIC_ACQUIRE))
    if (__atomic_compare_exchange_n(&s.done, &d, d + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) d++;
  __atomic_fetch_add(&finished, 1, __ATOMIC_RELAXED);
}
// The rings are bounded queues between deterministic stages: whether they can lock up does not depend on the workers' timing.
// So one pass over the graph without the work, at open, shows that this flow size cannot.
inline bool Pipe::dry_run() {
  begin(Io(), false);
  for (int k = 0; k < 2; k++) {      // without and with flow
    for (int i = 0; i < nst; i++) { st[i].on = k || st[i].chain < CHA; memset((void*)st[i].fin, 0, sizeof st[i].fin); st[i].done = st[i].next = st[i].on ? 0 : st[i].nblock; }
    int b, s;
    while ((s = claim(&b)) >= 0) finish(st[s], b);
    if (s != -2) return false;
  }
  cur = 0; held = 0;
  return true;
}

inline void Pipe::work(int id) {
  Worker k;
  k.lay(works + work_bytes * (size_t)id, w_(1), w_(2));
  uint64_t since = 0;
  int seen = -1;
  for (;;) {
    int b = 0;
    if (__atomic_load_n(&stop, __ATOMIC_RELAXED)) return;
    const int i = claim(&b);
    if (i == -2) return;
    if (i < 0) {
      const int now = __atomic_load_n(&finished, __ATOMIC_RELAXED);
      if (ticks && patience) {
        const uint64_t t = ticks();
        if (now != seen) { seen = now; since = t; }
        else if (t - since > patience) { __atomic_store_n(&stop, 1, __ATOMIC_RELAXED); return; }
      }
      L4K::rest();
      continue;
    }
    Stage& s = st[i];
    const int y0 = b * s.block, y1 = y0 + s.block < s.H ? y0 + s.block : s.H;
    const uint64_t t0 = ticks ? ticks() : 0;
    run(s, y0, y1, k);
    if (ticks) spent[id][slot(s)] += ticks() - t0;
    finish(s, b);
    seen = -1;
  }
}

// ---- the passes ------------------------------------------------------------------------------------------------------------
// a row of src enlarged; place: upy's for it. With a rim the rows outside src are zero, else its edge rows again
inline void Pipe::enlarged(const Img& src, int place, const UpX& u, bool rim, uint8_t* out, int ps) const {
  const int a = place >> 8;
  const uint8_t* ra = rim ? at(src, a) : row(src, clampi(a, 0, src.h - 1));
  const uint8_t* rb = rim ? at(src, a + 1) : row(src, clampi(a + 1, 0, src.h - 1));
  L4K::up_bytes(ra, rb, src.ps, place & 255, u, src.planes, rim, out, ps);
}
inline void Pipe::coarse_pairs(const Img& src, int place, const UpX& u, int shift, uint8_t* out, int ps) const {
  const int a = place >> 8;
  L4K::up_pairs(row(src, clampi(a, 0, src.h - 1)), row(src, clampi(a + 1, 0, src.h - 1)), place & 255, u, shift, out, ps);
}

// The rows of a ring or an image one after the other, from y on.
struct Rows {
  uint8_t *at, *end; ptrdiff_t rs, round;
  Rows(const Img& m, int y) : at(row(m, y)), end(m.p + (ptrdiff_t)m.ring * m.rs), rs(m.rs), round((ptrdiff_t)m.ring * m.rs) {}
  uint8_t* next() { uint8_t* const r = at; at += rs; if (at == end) at -= round; return r; }
};
// Pointers to `planes` planes of each of the rows from .. to of m (those outside it: zeros), row after row: three rows of it from any one
// on are what a convolution takes.
typedef const uint8_t* Table[(2 * MOST_ROWS + 1) * 8];
inline void table_of(const Img& m, int from, int to, int planes, const uint8_t* zero, const uint8_t** t) {
  Rows r(m, from < 0 ? 0 : from);
  for (int y = from; y <= to; y++) {
    const uint8_t* q = (unsigned)y < (unsigned)m.h ? r.next() : zero;
    for (int g = 0; g < planes; g++, q += m.ps) *t++ = q;
  }
}

inline void Pipe::run(Stage& s, int y0, int y1, Worker& k) {
  const int L = s.level, rows = y1 - y0;
  Table in;
  const uint8_t* p[MAX_PTRS];
  auto dealt = [&](const uint8_t* src, int srcps, int w, int planes, uint8_t* out, int ps) {
    for (int g = 0; g < planes; g++) L4K::deal_row(src + g * srcps, w, out + 2 * g * ps, out + (2 * g + 1) * ps);
  };
  // Where a block's rows go. A ring's memory last held another level's rows, of another length: the first time round, their margins are cleared.
  auto fresh = [&](const Img& m) { Rows r(m, y0), c = r; for (int y = y0; y < y1 && y < m.ring; y++) L4K::clear_margins(c.next(), m.ps, m.planes); return r; };
  switch (s.kind) {
    case K416: {                     // the pyramid's rows are dealt here, three at a time
      const Layer& l = layer[C416];
      const int w = w_(L), h = h_(L), src = pitch(w, 4), ps = s.out.ps;
      auto load = [&](int y, uint8_t* to) { if (y >= 0 && y < h) L4K::deal_row(io.mip[L] + (size_t)y * src, w, to, to + ps); };
      auto see = [&](int dy, int y, const uint8_t* r) { if (y < 0 || y >= h) r = zero; p[2 * dy] = r; p[2 * dy + 1] = r + ps; };
      L4K::fetch(io.mip[L] + (size_t)(y0 ? 2 * y0 - 1 : 0) * src, src, 4 * w, 2 * rows + 1);
      L4K::clear_margins(k.roll.p, ps, 3 * 2);
      uint8_t *above = k.roll.p, *below = above + 4 * ps;
      uint8_t* const here = above + 2 * ps;
      load(2 * y0 - 1, above);
      Rows out = fresh(s.out);
      for (int y = y0; y < y1; y++) {
        load(2 * y, here); load(2 * y + 1, below);
        see(0, 2 * y - 1, above); see(1, 2 * y, here); see(2, 2 * y + 1, below);
        L4K::conv_u8(l, p, out.next(), ps, s.out.w, nullptr, 0, nullptr, 0);
        uint8_t* const t = above; above = below; below = t;
      }
      break;
    }
    case K417: case K419: case K421: case K429: case K430: case KCONV: {
      const Layer& l = layer[s.layer];
      const bool keeps = s.kind == K421;
      const int a = 1 + l.s2, planes = a * l.planes, n = 3 * planes;
      table_of(s.in, a * y0 - 1, a * (y1 - 1) + 1, planes, zero, in);
      Rows out = keeps ? Rows(feat[cur][L], y0) : fresh(s.out);
      const Img& o = keeps ? feat[cur][L] : s.out;
      const uint8_t** q = in;
      for (int y = y0; y < y1; y++, q += a * planes) {
        const uint8_t** t = q;
        if (l.fold) {                // and the folded channel's plane of each row, after the others
          for (int i = 0; i < n; i++) p[i] = q[i];
          for (int dy = 0; dy < 3; dy++) { const uint8_t* r = q[dy * planes]; p[n + dy] = r + planes * s.in.ps; }
          t = p;
        }
        L4K::conv_u8(l, t, out.next(), o.ps, o.w, nullptr, 0, nullptr, 0);
      }
      break;
    }
    case K418: {                     // plus its own pass's first output; the result dealt for 419 and 420, plain for the menus
      const Img* un = L == 0 ? &st[s.reader[2].stage].in : nullptr;   // 427's input
      table_of(s.in, y0 - 1, y1, 2, zero, in);
      Rows add(s.aux, y0), out = fresh(s.out), plain = un ? fresh(*un) : out;
      for (int i = 0; i < rows; i++) {
        uint8_t* const o = un ? plain.next() : k.line.p;
        L4K::conv_u8(layer[C418], in + 2 * i, o, s.in.ps, s.in.w, add.next(), s.aux.ps, nullptr, 0);
        dealt(o, s.in.ps, s.in.w, 2, out.next(), s.out.ps);
      }
      break;
    }
    case K420: {
      table_of(s.in, y0 - 1, y1, 4, zero, in);
      Rows out = fresh(s.out), even(s.aux, 2 * y0);
      for (int i = 0; i < rows; i++) {
        for (int j = 0; j < 12; j++) p[j] = in[4 * i + j];
        const uint8_t* const u = even.next(); even.next();
        p[12] = u + s.aux.ps; p[13] = u + 3 * s.aux.ps;           // the even pixels of the even rows
        L4K::conv_u8(layer[C420], p, out.next(), s.out.ps, s.out.w, nullptr, 0, nullptr, 0);
      }
      break;
    }
    case K427: {
      if (!kept_in_vtcm) L4K::fetch(kept.p + (size_t)(y0 ? y0 - 1 : 0) * kept.rs, kept.rs, kept.rs - MARGIN, rows + 2);
      table_of(kept, y0 - 1, y1, 1, zero, in);
      Rows now(s.in, y0), out = fresh(s.out);
      for (int i = 0; i < rows; i++) {
        L4K::still_row(matcher[M427], in + i, now.next(), kept.ps, 2, kept.w, k.line.p, kept.ps);
        dealt(k.line.p, kept.ps, kept.w, 2, out.next(), s.out.ps);
      }
      break;
    }
    case KKEEP: {
      Rows from(s.in, y0), to(kept, y0);
      for (int y = y0; y < y1; y++) {
        const uint8_t* const f = from.next(); uint8_t* const t = to.next();
        for (int g = 0; g < 2; g++) L4K::copy_row(f + g * kept.ps, kept.ps - MARGIN, t + g * kept.ps);
      }
      break;
    }
    case K428: {
      if (!kept_in_vtcm) L4K::fetch(state.p + (size_t)(y0 ? 2 * y0 - 1 : 0) * state.rs, state.rs, state.rs - MARGIN, 2 * rows + 1);
      table_of(s.in, 2 * y0 - 1, 2 * y1 - 1, 4, zero, in);
      Rows out = fresh(s.out);
      for (int y = y0; y < y1; y++) {
        const int16_t* v[3];
        for (int dy = 0; dy < 3; dy++) v[dy] = (const int16_t*)at(state, 2 * y + dy - 1);
        L4K::state_sums(*blob, v, s.out.w, k.sums, k.step);
        L4K::conv_u8(layer[C428], in + 8 * (y - y0), out.next(), s.out.ps, s.out.w, nullptr, 0, k.sums, k.step);
      }
      break;
    }
    case K431: {
      const int S = state.w, ps = k.rim.ps;
      uint8_t *above = k.rim.p, *here = above + k.rim.rs, *below = here + k.rim.rs;
      enlarged(s.in, upy431[y0 - 1], up431, true, above, ps); enlarged(s.in, upy431[y0], up431, true, here, ps);
      for (int y = y0; y < y1; y++) {
        enlarged(s.in, upy431[y + 1], up431, true, below, ps);
        p[0] = above; p[1] = above + ps; p[2] = here; p[3] = here + ps; p[4] = below; p[5] = below + ps;
        L4K::conv_s16(layer[C431], p, k.pairs.p, k.pairs.ps, S, nullptr);
        L4K::mask_row(table, k.pairs.p, S, (int16_t*)row(state, y), io.mask + (size_t)y * pitch(S, 1));
        uint8_t* const t = above; above = here; here = below; below = t;
      }
      break;
    }
    case KMATCH: {
      const int f = (s.chain - CHA) / 2, d = s.dir;               // A, B or C; forwards searches the frame before
      const Img &moved = feat[d ? cur : cur ^ 1][L], &fixed = feat[d ? cur ^ 1 : cur][L];
      const Matcher& m = matcher[f == 0 ? M405 : f == 1 ? M411 : M422];
      const int planes = f == 1 ? 4 : 2, ps = fixed.ps;
      const bool coarse = f < 2 && L + 1 < (f ? (n < B_LEVELS ? n : B_LEVELS) : n);
      Rows out = fresh(s.out);
      for (int y = y0; y < y1; y++) {
        const uint8_t* fl[2] = {nullptr, nullptr};
        if (f == 2) { fl[0] = row(flow[d][L], y); if (L < B_LEVELS) fl[1] = row(flow[2 + d][L], y); }
        else if (coarse) { coarse_pairs(flow[2 * f + d][L + 1], upy[L][y], up[L], 6, k.pairs.p, ps); fl[0] = k.pairs.p; }
        L4K::match_row(m, moved, fixed, fl, y, k.line.p, ps, k.gather);
        uint8_t* const o = out.next();
        dealt(k.line.p, ps, fixed.w, planes, o, s.out.ps);
        if (f == 0) {                // the ninth channel's window is one word
          L4K::deal_row(k.line.p + 2 * ps, fixed.w, k.deal2.p, k.deal2.p + k.deal2.ps);
          L4K::fold_row(k.deal2.p, k.deal2.p + k.deal2.ps, s.out.w, o + 4 * s.out.ps);
        }
      }
      break;
    }
    case KFLOW: case KBLEND: {       // the quarter-size features enlarged, three rows at a time; the coarser level's values
      const bool c = s.kind == KBLEND;
      const int planes = s.in.planes, S = s.out.w, SH = s.out.h, ps = s.out.ps, rs = planes * ps;
      const int f = c ? 0 : (s.chain - CHA) / 2, d = s.dir;
      const Img* above_ = L + 1 >= n ? nullptr : c ? &blend[d][L + 1] : f && L + 1 >= B_LEVELS ? nullptr : &flow[2 * f + d][L + 1];
      uint8_t *above = k.roll.p, *here = above + rs, *below = here + rs;
      auto load = [&](int y, uint8_t* to) { if (y >= 0 && y < SH) enlarged(s.in, upy[L][y], up[L], false, to, ps); };
      auto see = [&](int dy, int y, const uint8_t* r) { if (y < 0 || y >= SH) r = zero; for (int g = 0; g < planes; g++) p[planes * dy + g] = r + g * ps; };
      L4K::clear_margins(k.roll.p, ps, 3 * planes);
      load(y0 - 1, above); load(y0, here);
      Rows out(s.out, y0);
      for (int y = y0; y < y1; y++) {
        load(y + 1, below);
        see(0, y - 1, above); see(1, y, here); see(2, y + 1, below);
        if (above_) { coarse_pairs(*above_, upy[L][y], up[L], c ? 7 : 6, k.pairs.p, ps); if (c) L4K::scale_pairs(k.pairs.p, S, blob->k426); }
        uint8_t* const o = out.next();
        L4K::conv_s16(layer[s.layer], p, o, ps, S, above_ ? k.pairs.p : nullptr);
        if (L == 0 && !c) L4K::half_row((const int16_t*)o, 2 * S, (uint16_t*)(io.flow[2 * f + d] + (size_t)y * pitch(S, 4)));
        if (L == 0 && c) L4K::halves_row((const int16_t*)o, S, (uint16_t*)(io.blend[d] + (size_t)y * pitch(S, 2)), (uint16_t*)(io.blend[2 + d] + (size_t)y * pitch(S, 2)));
        uint8_t* const t = above; above = here; here = below; below = t;
      }
      break;
    }
    case K403:
      for (int y = y0; y < y1; y++) for (int o = 0; o < 2; o++) {
        L4K::warp_row(blend[o][0], row(flow[3 - o][0], y), y, k.vals, k.gather);
        L4K::half_row(k.vals, blend[o][0].w, (uint16_t*)(io.moved[o] + (size_t)y * pitch(blend[o][0].w, 2)));
      }
      break;
    default: break;
  }
}

}  // namespace l4
