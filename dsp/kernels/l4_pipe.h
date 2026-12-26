// SPDX-License-Identifier: GPL-3.0-or-later
// LSFG 4's analysis of one game frame as a graph of row streams. Every pass is a stage that makes its image a few rows at a
// time, as soon as the rows it reads are there; between two passes lie rings of a few rows in VTCM, not whole images. The
// workers all run work(): claim the first block of rows in the list that is ready, make it, tell the others.
//
// Rings are kept once for each kind of chain (features, flow A forwards, ...) and used level after level, coarse to fine.
// L4K is the kernels' namespace: l4::hvx, or l4::ref for the plain C++ ones; the results are the same bytes.
//
// With the matrix unit (plan's `with_unit`) another graph gives the same bytes: one more worker, without a vector unit, does the
// convolutions of the features and of the networks on it (l4_hmx.h). A whole chain of them is one stage there, KUNIT: for each
// block of rows one convolution after the other. The other workers do the rest.
#pragma once
#include <stdlib.h>

#include "l4_hmx.h"
#ifndef L4K
#include "l4_hvx.h"
#define L4K l4::hvx
#endif

namespace l4 {

enum Kind : uint8_t { K416, K417, K418, K419, K420, K421, K427, KKEEP, K428, K429, K430, K431, KMATCH, KCONV, KFLOW, KBLEND, K403, KDEAL, KSTORE, KUNIT, NKIND };
enum Chain : uint8_t { CHF, CHU, CHA, CHB = CHA + 2, CHC = CHB + 2, CHD = CHC + 2, NCHAIN };   // + the direction

// What a stage's blocks run on. A worker has one of them and takes that unit's blocks only.
enum Unit : uint8_t { VECTOR, MATRIX, NUNIT };

struct Need { int16_t stage; int8_t mul, shift, add; };          // rows below (y1 * mul >> shift) + add of that stage (or all)
struct Reader { int16_t stage; int8_t mul, shift, sub; int16_t ring; };   // rows from w on still read mine from (w * mul >> shift) - sub on
struct Stage {
  Kind kind; Chain chain; uint8_t level, dir;
  Unit unit;
  bool on;
  int16_t H, block, nblock, layer;
  int nneed, nreader;
  Need need[6];
  Reader reader[4];
  Img in, out, aux;
};
// How far a stage is, and what its next block waits for: each a number of rows (`want`) of another stage
struct Turn {
  int16_t next, done, rows;          // blocks claimed; blocks finished with none missing before; their rows
  int16_t nblock, block, H;
  uint32_t fin;                      // of the 32 blocks from `done` on, those that are finished
  int16_t miss;                      // what its next block still waits for: so many of
  int16_t in, nin, out, nout;        // the waits from `in` on; and the others' waits for this stage: from[out] on
  int16_t unit, bit;                 // its place in `open`
};
// For its rows up to y1 the stage `to` wants min((y1 * mul + add) >> shift, most) rows of `of`, none if y1 <= free
struct Wait { int16_t to, of, want, most, free, mul, shift, add; };

constexpr int MAX_STAGES = 6 * MAX_LEVELS + 6 + 2 * (6 * MAX_LEVELS + 6 * B_LEVELS + 5 * MAX_LEVELS) + 1;
constexpr int OPEN = (MAX_STAGES + 31) / 32;   // words with a bit for each stage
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
inline int lesser(int a, int b) { return a < b ? a : b; }          // (the DSP's build has no C++ library)
inline int pitch(int w, int bytes) { return (w * bytes + 127) & ~127; }

struct Worker;                       // a worker's buffers, below

class Pipe {
 public:
  // Sizes only: false for a flow size this cannot take. After it: vtcm_bytes(), ddr_bytes().
  // with_unit: one more worker, work(threads, MATRIX), on a thread that has the matrix unit; false if this does not fit.
  bool plan(int w, int h, int threads, const Blob* b, size_t vtcm_most, bool with_unit = false);
  size_t vtcm_bytes() const { return vneed; }
  size_t ddr_bytes() const { return dneed; }
  void place(uint8_t* vtcm, uint8_t* ddr);                        // 2 KB and 128 bytes aligned; clears what must be zero
  void begin(const Io& io, bool reset);                           // before the workers' work()
  void work(int worker, Unit unit = VECTOR);                      // every worker once a frame
  void back(Unit unit) { if (unclaimed[unit] > 0) __atomic_store_n(&stop, 1, __ATOMIC_RELAXED); }   // all this unit's workers are: who still waits for blocks they left stops
  bool end();                                                     // after them: false if the graph stopped
  bool generated() const { return gen; }                          // whether flow and blend values were made (there was a frame before)
  int level_count() const { return n; }
  uint64_t (*ticks)() = nullptr;                                  // a clock for the counts below, and for giving up
  uint64_t patience = 0;                                          // ticks without any block finished before work() gives up
  uint64_t spent[9][NSLOT] = {};                                  // [worker][slot()]
  int blocks_run = 0;
#ifdef L4_TRACE                       // each block as it was made: when its worker asked, began and ended, in ticks
  struct Event { uint32_t asked, began, ended; int16_t stage, block; int32_t looks; };
  Event* events[9] = {};             // [worker]: room for L4_TRACE of them
  int nevent[9] = {};
  const Stage& stage(int i) const { return st[i]; }
  int stages() const { return nst; }
#endif
  static int slot(const Stage& s) {
    if (s.kind == K403) return 12;
    if (s.chain < CHA) return s.kind < KMATCH ? s.kind : s.chain == CHF ? K416 : K429;
    return 13 + (s.kind != KMATCH) + 2 * ((s.chain - CHA) / 2);
  }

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
  // who has what, behind `lock`. Looking through all the stages for each block costs as much as a third of the work, so each
  // stage's next block counts what it waits for, and `open` has a bit for each stage whose next block can be made: first the
  // stages of one unit, then those of the next
  Turn turn[MAX_STAGES];
  Wait wait[8 * MAX_STAGES];
  int16_t from[8 * MAX_STAGES];
  uint32_t open[NUNIT * OPEN];
  int unclaimed[NUNIT] = {};
  volatile int lock = 0, worth[NUNIT] = {};   // worth: whether to ask for a block: there may be one, or none will come any more
  struct Start { Turn turn[MAX_STAGES]; Wait wait[8 * MAX_STAGES]; uint32_t open[NUNIT * OPEN]; int unclaimed[NUNIT], blocks, waits; bool known; };
  Start full = {};                   // all that as it is when a frame with flow and blend starts
  // the matrix unit's
  bool matrix = false;
  // What the graph for it takes of the fast memory, by size: the more, the less its workers wait for each other.
  struct Way {
    uint8_t rows;                    // of a matrix block at level 0; a vector block's of the matching there are twice as many
    bool kept_in, apart, over, far;  // the menu detection's memory in the VTCM; level 0's features in rings of their own; the backward
                                     // chains' rings where the features' and the menus' were; level 0's flow B beside the VTCM for 403
    uint8_t deep;                    // blocks in a ring between a vector pass and the unit
  } way = {};
  static constexpr Way WAYS[] = {{8, 1, 1, 0, 0, 4}, {8, 1, 1, 1, 0, 4}, {8, 1, 0, 0, 0, 4}, {8, 1, 0, 1, 1, 4}, {8, 0, 1, 0, 0, 4}, {8, 0, 1, 1, 1, 4}, {8, 0, 0, 1, 1, 4}, {8, 0, 0, 1, 1, 3},
                                 {4, 1, 1, 0, 0, 4}, {4, 1, 1, 1, 1, 4}, {4, 0, 1, 0, 0, 4}, {4, 0, 1, 1, 1, 4}, {4, 0, 0, 1, 1, 4}, {4, 0, 0, 1, 1, 3}};
  static constexpr int NWAYS = (int)(sizeof WAYS / sizeof *WAYS);
  int first_way = 0;                 // (to try the others)
  hmx::UnitLayer ul[NCONV];
  struct Passes { hmx::Pass pass[6]; int n; } passes[7 * MAX_LEVELS + 1];
  int npasses = 0;
  uint8_t* wiped = nullptr;          // the scales and biases of a conversion to zeros
  Img feat[2][MAX_LEVELS], flow[4][MAX_LEVELS], blend[2][MAX_LEVELS];
  Img beside[2];                     // level 0's flow B, for 403, when the VTCM has only a ring of it
  Img kept, state;                   // the features and the state the menu detection keeps, in place from frame to frame
  int cur = 0, held = 0;
  int spread = 0;                    // levels whose planes of features lie an odd number of lines apart
  bool gen = false, kept_in_vtcm = false;
  int rows = 0;                      // of a block at level 0
  Io io;
  uint8_t* zero = nullptr;
  alignas(128) uint8_t table[256];   // the sigmoid
  size_t vneed = 0, dneed = 0, work_bytes = 0, vclear = 0;
  uint8_t *vbase = nullptr, *dbase = nullptr, *works = nullptr;
  volatile int stop = 0, finished = 0;

  int w_(int k) const { return half(W, k); }
  int h_(int k) const { return half(H, k); }
  void build(uint8_t* v, uint8_t* d);
  int add(Kind k, Chain c, int level, int dir, int rows, int block);
  void need(int s, int on, int mul, int shift, int add_) { st[s].need[st[s].nneed++] = {(int16_t)on, (int8_t)mul, (int8_t)shift, (int8_t)add_}; }
  void reads(int s, int from, int mul, int shift, int sub, int ring) { st[from].reader[st[from].nreader++] = {(int16_t)s, (int8_t)mul, (int8_t)shift, (int8_t)sub, (int16_t)ring}; }
  static bool on_unit(int k) { return k != C410 && k != C415 && k != C426 && k != C428 && k != C431; }
  static int phases(int k) { return k == C416 || k == C417 || k == C418 ? 2 : 1; }   // these three's output is at S(level + 1), in 2 x 2 phases
  size_t unit_layer(int k, uint8_t* mem) { return hmx::make_unit(ul[k], layer[k], phases(k), layer[k].s2 ? 0 : 1, k == C418 ? 2 : 1, mem); }
  static constexpr int FTOP = 4;     // the features' image lies four rows down in their last sheet
  static int blocks_of(int c, int h, int b) { return (h + (c == CHF ? FTOP : c < CHB ? 3 : 2) + b - 1) / b; }    // what a chain goes through: its last sheet's rows, and one of zeros below for 431
  size_t unit_rings(int c, int L, int b, uint8_t* mem, Img* m) const;
  int unit_rows(int c, int L) const;
  void build_unit(uint8_t* v, size_t* used);
  void run_unit(const Stage& s, int y);
  uint8_t* phase_row(const Img& m, int y, int first, int planes, bool inside) const;
  bool connect();
  bool look(int i);
  void start(bool all);
  int take(int i);
  int claim(Unit u, int* block);
  void finish(int i, int b);
  int next_block(Unit u, int i, int* block);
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
    const int wide = w1 > 2 * w2 ? w1 : 2 * w2;                  // two planes at S(1) or four at S(2)
    line = img(p, wide, 1, 3);
    pairs = img(p, w1, 3, 1);
    deal2 = img(p, w2, 1, 2);
    vals = (int16_t*)p; p += (2 * w1 + 127) & ~127;
    gather = p;                                                  // no pass that gathers uses the others
    roll = img(p, wide, 3, 3);
    rim = img(p, w1, 3, 2); rim.rs += MARGIN; p += 3 * MARGIN;   // (with pixels in their margins: no two rows share one)
    step = (w2 + 31) & ~31;
    sums = (int32_t*)p; p += 8 * 4 * step;
    if (p < gather + GATHER_BYTES) p = gather + GATHER_BYTES;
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
inline Img image(Arena& a, int w, int h, int planes, int ring, int zeros, int more = 0) {   // more: bytes between the planes
  Img m; m.w = w; m.h = h; m.planes = planes; m.ps = plane_stride(w) + more; m.rs = planes * m.ps; m.ring = ring < h ? ring : h;
  if (m.ring < h) m.per = (uint32_t)((((uint64_t)1 << 32) + (uint64_t)m.ring - 1) / (uint64_t)m.ring);
  m.p = a.take((size_t)(m.ring + 2 * zeros) * m.rs + MARGIN) + (size_t)zeros * m.rs + MARGIN;
  return m;
}
}  // namespace pipe_detail

// Everything's place, and the stages in the order the workers look for work: what the finer levels wait for first, and in a
// chain the late passes before the early ones, so that rings empty. Runs once to count bytes and once with the real addresses.
inline void Pipe::build(uint8_t* v, uint8_t* d) {
  using namespace pipe_detail;
  Arena va = {v, 0}, da = {d, 0};
  nst = 0;
  // a gather takes from all four planes at once, and quickly only if they lie an odd number of lines apart
  for (int L = 0; L < n; L++) {      // the two frames' features, one above the other with the zero rows between them shared
    Img m; m.w = w_(L + 2); m.h = m.ring = h_(L + 2); m.planes = 4; m.ps = plane_stride(m.w) + (L < spread && plane_stride(m.w) % 256 == 0 ? 128 : 0); m.rs = 4 * m.ps;
    m.p = va.take((size_t)(2 * m.h + 3 * MROWS) * m.rs + MARGIN) + (size_t)MROWS * m.rs + MARGIN;
    feat[0][L] = feat[1][L] = m;
    feat[1][L].p += (size_t)(m.h + MROWS) * m.rs;
  }
  // (level 0's flow A is read by C alone, row by row: four blocks of it are enough)
  for (int f = 0; f < 4; f++) for (int L = 0; L < n; L++) if (f < 2 || L < B_LEVELS)
    flow[f][L] = image(va, w_(L + 2), h_(L + 2), 1, !L && (f < 2 || (matrix && way.far)) ? 4 * (matrix ? 2 * way.rows : rows) : h_(L + 2), 0);
  for (int f = 0; f < 2; f++) for (int L = 0; L < n; L++) blend[f][L] = image(va, w_(L + 2), h_(L + 2), 1, h_(L + 2), L ? 0 : 3);
  auto table = [&](UpX& t, int S, int from) { uint8_t* m = va.take(up_bytes_of_table(S)); if (v) make_up(t, m, S, from); };
  for (int L = 0; L < n; L++) table(up[L], w_(L + 2), w_(L + 3));
  table(up431, w_(1), w_(2));
  auto wide = [&](auto& l) { uint8_t* m = va.take((size_t)wide_bytes(l.cout)); l.wide = v ? make_wide(m, l) : nullptr; };
  for (int k = 0; k < NCONV; k++) if (!matrix || !on_unit(k)) wide(layer[k]);
  for (Matcher& m : matcher) wide(m);
  { const int a = 3 * plane_stride(w_(1)), b = 8 * plane_stride(w_(2)); zero = va.take((size_t)(a > b ? a : b) + 2 * MARGIN) + MARGIN; }
  Arena& ka = kept_in_vtcm ? va : da;
  kept = image(ka, w_(1), h_(1), 2, h_(1), 0);
  for (Img& m : beside) if (matrix && way.far) m = image(da, w_(2), h_(2), 1, h_(2), 0);
  state.w = w_(1); state.h = state.ring = h_(1); state.planes = 1; state.ps = state.rs = MARGIN + pitch(w_(1), 2);
  state.p = ka.take((size_t)state.h * state.rs + MARGIN) + MARGIN;
  vclear = va.used;
  if (matrix) {
    build_unit(v, &va.used);
    works = va.take(work_bytes * (size_t)T);
    vneed = va.used; dneed = da.used;
    return;
  }

  // one ring region for each kind of chain, big enough for level 0 in blocks of `rows` rows; coarser levels take bigger blocks. The
  // features have two, for even and for odd levels: a level's features wait for nothing but the pyramid, and made while the coarser
  // one's are still in use they fill the time in which the coarse levels' flow keeps one or two workers busy
  constexpr int ODD = CHD;           // (403 has no rings)
  size_t room[NCHAIN] = {}, used[NCHAIN] = {}, start[NCHAIN] = {};
  auto region = [](int c, int L) { return c == CHF && L & 1 ? ODD : c; };
  auto fits = [&](int c, int L, int b) {                          // the bytes of a chain's rings at level L
    auto bytes = [](int w, int h, int planes, int k) { return (size_t)(k < h ? k : h) * planes * plane_stride(w) + MARGIN; };
    const int w1 = w_(L + 1), h1 = h_(L + 1), w2 = w_(L + 2), h2 = h_(L + 2), w3 = w_(L + 3), h3 = h_(L + 3);
    size_t t = 0;
    auto r = [&](int w, int h, int planes, int k) { t += (bytes(w, h, planes, k) + 127) & ~(size_t)127; };
    if (c == CHF) { r(w1, h1, 2, 4 * b); r(w1, h1, 2, 3 * b + 2); r(w2, h1, 4, 6 * b); r(w2, h2, 4, 3 * b + 2); r(w2, h2, 4, 3 * b + 2); if (!L) r(w1, h1, 2, 4 * b); }
    else if (c == CHU) { r(w2, h1, 4, 5 * b); for (int k = 0; k < 3; k++) r(w2, h2, 2, 3 * b + 4); }
    else { const bool C = c >= CHC; r(w3, h2, C ? 4 : c >= CHB ? 8 : 5, 5 * b); for (int k = 0; k < (c < CHB ? 4 : 3); k++) r(w3, h3, C ? 2 : 4, 3 * b + 4); }
    return t;
  };
  for (int c = 0; c < NCHAIN; c++) if (c != ODD || n > 1) {
    start[c] = va.used;
    va.take(room[c] = c == ODD ? fits(CHF, 1, rows) : fits(c, 0, rows));
  }
  int block[NCHAIN][MAX_LEVELS];
  for (int c = 0; c < CHD; c++) for (int L = 0; L < n; L++) {
    int b = rows;
    while (b + 4 <= MOST_ROWS && L && fits(c, L, b + 4) <= room[region(c, L)]) b += 4;
    block[c][L] = b;
  }
  int level = 0;                     // being laid out
  auto ring = [&](Chain c, int w, int h, int planes, int k) {
    const int g = region(c, level);
    Arena a = {v + start[g], used[g]};
    const Img m = image(a, w, h, planes, k, 0);
    used[g] = a.used;
    return m;
  };

  int f421[MAX_LEVELS], f418 = -1, a410[2][MAX_LEVELS + 1], b415[2][MAX_LEVELS + 1], c426[2][MAX_LEVELS + 1], k403 = -1;
  for (int k = 0; k < 2; k++) a410[k][n] = c426[k][n] = b415[k][n < B_LEVELS ? n : B_LEVELS] = -1;
  k403 = add(K403, CHD, 0, 2, h_(2), 8);         // (2: both directions)
  for (int L = level = n - 1; L >= 0; level = --L) {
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

    used[region(CHF, L)] = 0;
    static const int16_t flayer[6] = {C416, C417, C418, C419, C420, C421};
    for (int i = 0; i < 6; i++) st[f_[i]].layer = flayer[i];
    if (L + 2 < n) need(f_[0], f421[L + 2], 0, 0, ALL);          // it has left the rings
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
      if (f == 2 && !L) reads(q[0], a_[k][5], 1, 0, 0, flow[k][0].ring);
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
}
// ---- the graph with the matrix unit ----
// The sheets between a chain's passes, in the passes' order: two blocks of each, more where a vector pass writes or reads.
inline size_t Pipe::unit_rings(int c, int L, int b, uint8_t* mem, Img* m) const {
  size_t t = 0;
  const int up_ = c < CHA ? 2 : 3, w = w_(L + up_), h = h_(L + up_), all = blocks_of(c, h, b), deep = way.deep;
  auto sheet = [&](int planes, int blocks, int top, int zeros) {
    *m = hmx::make_sheet(mem + t, w, h, planes, b, blocks < all ? blocks : all, top, zeros);
    if (blocks >= all) m->per = 0;
    t += hmx::sheet_bytes(*m++, zeros);
  };
  if (c == CHF) {
    sheet(16, deep, 0, 1); sheet(8, 2, 0, 2); sheet(8, 2, 1, 2); sheet(8, L ? 2 : deep, 2, 1); sheet(4, 2, 2, 2); sheet(4, 2, 3, 2); sheet(4, deep, FTOP, 0);
  } else if (c == CHU) {
    pipe_detail::Arena a = {mem, 0};
    *m++ = pipe_detail::image(a, w, h_(L + 1), 4, 5 * b, 0);
    t = (a.used + hmx::TILE - 1) & ~(size_t)(hmx::TILE - 1);
    sheet(2, deep, 0, 2); sheet(2, 2, 1, 2); sheet(2, deep, 2, 0);
  } else {
    const int nc = c < CHB ? 4 : 3;
    sheet(c < CHB ? 12 : c < CHC ? 16 : 8, deep, 0, 1);
    for (int i = 0; i < nc; i++) sheet(c < CHC ? 4 : 2, i < nc - 1 ? 2 : deep, i, i < nc - 1 ? 2 : 0);
  }
  return t;
}
// Rows of a block: a coarser level takes as many as fit where the finest one's in those rings lie.
inline int Pipe::unit_rows(int c, int L) const {
  Img m[8];
  int b = way.rows;
  const int finest = L && c == CHF && way.apart;
  if (L > finest) for (const size_t room = unit_rings(c, finest, b, nullptr, m); b < 32 && b <= h_(L + (c < CHA ? 2 : 3)) && unit_rings(c, L, 2 * b, nullptr, m) <= room;) b *= 2;
  return b;
}
inline void Pipe::build_unit(uint8_t* v, size_t* used) {
  auto take = [&](size_t bytes) { uint8_t* p = v + *used; *used += (bytes + hmx::TILE - 1) & ~(size_t)(hmx::TILE - 1); return p; };
  *used = (*used + hmx::TILE - 1) & ~(size_t)(hmx::TILE - 1);
  wiped = take(256);
  for (int k = 0; k < NCONV; k++) if (on_unit(k)) { uint8_t* m = take(unit_layer(k, nullptr)); if (v) unit_layer(k, m); }
  Img m[8];
  uint8_t *start[NCHAIN], *coarse;       // coarse: the features' from level 1 on
  auto room = [&](int c, int L) { return unit_rings(c, L, way.rows, nullptr, m); };
  size_t shared = room(CHF, 0) + (way.apart ? room(CHF, 1) : 0) + room(CHU, 0), backward = 0;
  for (int c = CHA; c < CHD; c++) if (!((c - CHA) & 1) || !way.over) start[c] = take(room(c, 0)); else backward += room(c, 0);
  start[CHF] = coarse = take(shared > backward ? shared : backward);
  if (way.apart) coarse += room(CHF, 0);
  start[CHU] = start[CHF] + shared - room(CHU, 0);
  if (way.over) { start[CHA + 1] = start[CHF]; start[CHB + 1] = start[CHA + 1] + room(CHA, 0); start[CHC + 1] = start[CHB + 1] + room(CHB, 0); }

  struct Mask { int w, h, b, rs; const uint8_t* p; } masks[8 * MAX_LEVELS]; int nmasks = 0;
  auto mask_of = [&](int w, int h, int b, int rs) {               // (they only differ in the rows of an image lower than a block)
    if (h > b) h = b;
    for (int i = 0; i < nmasks; i++) if (masks[i].w == w && masks[i].h == h && masks[i].b == b && masks[i].rs == rs) return masks[i].p;
    uint8_t* p = take(hmx::mask_bytes(h, b, rs));
    if (v) hmx::make_mask(p, w, h, b, rs);
    masks[nmasks++] = {w, h, b, rs, p};
    return (const uint8_t*)p;
  };
  // Every image in blocks has as many as its chain goes through; `each` rows of them to one of the stage's.
  auto rows_in = [&](int i, const Img& a, int b, int each, int by) { st[i].H = (int16_t)(each * blocks_of(st[i].chain, a.h, b) * b); st[i].block = (int16_t)by; st[i].nblock = (int16_t)((st[i].H + by - 1) / by); };
  // The stage of a chain of layers k, k + 1, ... through the sheets a[0], a[1], ...
  auto chain = [&](int i, int k, int count, const Img* a, int b) {
    Stage& s = st[i];
    s.layer = (int16_t)npasses; s.in = a[0]; rows_in(i, a[0], b, 1, b);
    Passes& q = passes[npasses++];
    q.n = count;
    for (int j = 0; j < count; j++, k++) {
      hmx::Pass& p = q.pass[j];
      const int t = phases(k), W = t == 2 ? w_(s.level + 1) : a[0].w, H = t == 2 ? h_(s.level + 1) : a[0].h;
      p.u = &ul[k]; p.in = a[j]; p.second = a[k == C418 ? 1 : k == C420 ? 3 : 0]; p.out = a[j + 1];
      for (int f = 0; f < t * t; f++) { p.rows[f] = (H - f / t + t - 1) / t; p.mask[f] = mask_of((W - f % t + t - 1) / t, p.rows[f], b, a[0].rs); }
    }
  };

  // The stages, in the order the workers look for work: what keeps the unit going, and lets its rings empty, first; then the nets from the
  // coarsest level on, the late passes before the early ones; the menus' fill the gaps.
  npasses = 0;
  int k403[2], deal[MAX_LEVELS], store[MAX_LEVELS], feature[MAX_LEVELS], q[MAX_LEVELS][3][2][3];     // q: A, B, C; forwards, backwards; match, net, flow
  auto on_matrix = [&](int c, int L, int k) { const int i = add(KUNIT, (Chain)c, L, k, 1, 1); st[i].unit = MATRIX; return i; };
  const int r = way.rows, h1 = h_(1);
  for (int k = 0; k < 2; k++) k403[k] = add(K403, CHD, 0, k, h_(2), 8);
  for (int L = n - 1; L >= 0; L--) {
    const int b = unit_rows(CHF, L);
    store[L] = add(KSTORE, CHF, L, 0, h_(L + 2), b);
    deal[L] = add(KDEAL, CHF, L, 0, 1, 1);
  }
  const int keep = add(KKEEP, CHU, 0, 0, h1, r), k427 = add(K427, CHU, 0, 0, h1, r);
  for (int L = n - 1; L >= 0; L--) {
    for (int f = 2; f >= 0; f--) for (int k = 0; k < 2; k++) if (f != 1 || L < B_LEVELS) {
      const int c = CHA + 2 * f + k, by = lesser(2 * unit_rows(c, L), MOST_ROWS);
      q[L][f][k][2] = add(f == 2 ? KBLEND : KFLOW, (Chain)c, L, k, h_(L + 2), by);
      q[L][f][k][1] = on_matrix(c, L, k);
      q[L][f][k][0] = add(KMATCH, (Chain)c, L, k, 1, by);
    }
    feature[L] = on_matrix(CHF, L, 0);
  }
  const int k431 = add(K431, CHU, 0, 0, h1, 2 * r), menu = on_matrix(CHU, 0, 0), k428 = add(K428, CHU, 0, 0, 1, r);

  Img shrunk = {};
  for (int L = n - 1; L >= 0; L--) {
    const int b = unit_rows(CHF, L), before = L + 1 < n && (L || !way.apart) ? L + 1 : 0;           // the level that had the rings before
    unit_rings(CHF, L, b, L ? coarse : start[CHF], m);
    shrunk = m[3];
    st[deal[L]].out = m[0]; rows_in(deal[L], m[0], b, 1, lesser(b, 8));
    if (before) { need(deal[L], feature[before], 0, 0, ALL); need(deal[L], store[before], 0, 0, ALL); }
    chain(feature[L], C416, 6, m, b);
    need(feature[L], deal[L], 1, 0, 0); reads(feature[L], deal[L], 1, 0, 1, m[0].ring);
    st[store[L]].in = m[6];
    need(store[L], feature[L], 1, 0, FTOP); reads(store[L], feature[L], 1, 0, -FTOP, m[6].ring);

    for (int f = 0; f < 3; f++) for (int k = 0; k < 2; k++) {     // A, B, C
      if (f == 1 && L >= B_LEVELS) continue;
      const int c = CHA + 2 * f + k, rows_ = unit_rows(c, L), nc = f == 0 ? 4 : 3, first = f == 0 ? C406 : f == 1 ? C412 : C423;
      const int match = q[L][f][k][0], net = q[L][f][k][1], last = q[L][f][k][2];
      unit_rings(c, L, rows_, start[c], m);
      st[match].out = m[0]; rows_in(match, m[0], rows_, 2, st[match].block > 1 ? st[match].block : 1);
      need(match, store[L], k ? 0 : 1, 0, k ? ALL : 0);           // backwards searches the new frame: all of it first
      if (L + 1 < (f == 1 ? lesser(n, B_LEVELS) : n)) need(match, q[L + 1][f][k][2], 0, 0, ALL);
      else if (k && way.over && f < 2) { const int before[] = {feature[0], store[0], keep, menu, k431}; for (int i : before) need(match, i, 0, 0, ALL); }      // they have left the rings
      if (f == 2) for (int g = 0; g < 2; g++) if (!g || L < B_LEVELS) {
        need(match, q[L][g][k][2], 1, 0, 0);
        if (!L && (!g || way.far)) reads(match, q[L][g][k][2], 1, 0, 0, flow[2 * g + k][0].ring);
      }
      chain(net, first, nc, m, rows_);
      need(net, match, 2, 0, 0); reads(net, match, 2, 0, 1, 2 * m[0].ring);
      Stage& s = st[last];
      s.in = m[nc]; s.layer = (int16_t)(first + nc);
      need(last, net, 1, 1, 2 + s.in.top); reads(last, net, 1, 1, 2 - s.in.top, s.in.ring);
      s.out = f == 2 ? blend[k][L] : flow[2 * f + k][L];
    }
  }
  unit_rings(CHU, 0, r, start[CHU], m);
  st[k427].in = st[keep].in = shrunk; st[k427].out = m[0];
  need(k427, feature[0], 1, 1, 1 + shrunk.top); reads(k427, feature[0], 1, 1, -shrunk.top, shrunk.ring);
  need(keep, k427, 1, 0, 1); reads(keep, feature[0], 1, 1, -shrunk.top, shrunk.ring);
  st[k428].in = m[0]; st[k428].layer = C428; st[k428].out = m[1]; rows_in(k428, m[1], r, 1, r);
  need(k428, k427, 2, 0, 0); reads(k428, k427, 2, 0, 1, m[0].ring);
  chain(menu, C429, 2, m + 1, r);
  need(menu, k428, 1, 0, 0); reads(menu, k428, 1, 0, 2, m[1].ring);
  // (431 writes the state 428 reads: its rows y need 428's up to y / 2 + 3, as in build)
  st[k431].in = m[3]; st[k431].layer = C431;
  need(k431, menu, 1, 1, 2 + m[3].top); reads(k431, menu, 1, 1, 2 - m[3].top, m[3].ring);
  for (int k = 0; k < 2; k++) { need(k403[k], q[0][2][k][2], 0, 0, ALL); need(k403[k], q[0][1][1 - k][2], 0, 0, ALL); }
}

// The stages' needs and readers as waits, both kinds alike: a stage's block goes into its ring when the reader is so far that
// (rows * mul >> shift) - sub, the first row it still reads, has left the ring's places.
inline bool Pipe::connect() {
  int n = 0, m = 0;
  for (int i = 0; i < nst; i++) {
    const Stage& s = st[i]; Turn& t = turn[i];
    t = Turn(); t.nblock = s.nblock; t.block = s.block; t.H = s.H; t.in = (int16_t)n;
    t.unit = s.unit; t.bit = (int16_t)(s.unit * OPEN * 32 + i);
    if (n + s.nneed + s.nreader + 1 > 8 * MAX_STAGES) return false;
    auto put = [&](int of, int free, int mul, int shift, int plus) {
      wait[n++] = {(int16_t)i, (int16_t)of, 0, st[of].H, (int16_t)free, (int16_t)mul, (int16_t)shift, (int16_t)plus};
    };
    for (int k = 0; k < s.nneed; k++) {
      const Need& d = s.need[k];
      if (d.add == ALL) put(d.stage, -1, 0, 0, st[d.stage].H); else put(d.stage, -1, d.mul, d.shift, d.add << d.shift);
    }
    for (int k = 0; k < s.nreader; k++) {
      const Reader& r = s.reader[k]; const int q = r.sub - r.ring;   // the least w with w * mul >> shift >= y1 + q
      if (r.shift) put(r.stage, r.ring, 1 << r.shift, 0, q * (1 << r.shift)); else put(r.stage, r.ring, 1, r.mul >> 1, q + r.mul - 1);
    }
    if (s.nblock > 32) put(i, -1, 1, 0, -32 * s.block);           // `fin` has room for 32 blocks
    t.nin = (int16_t)(n - t.in);
  }
  for (int i = 0; i < nst; i++) {
    turn[i].out = (int16_t)m;
    for (int k = 0; k < n; k++) if (wait[k].of == i) from[m++] = (int16_t)k;
    turn[i].nout = (int16_t)(m - turn[i].out);
  }
  full.waits = n; full.known = false;
  return true;
}

inline bool Pipe::plan(int w, int h, int threads, const Blob* b, size_t vtcm_most, bool with_unit) {
  if (w < 32 || h < 32 || w > 8192 || h > 8192 || threads < 1 || threads > 8) return false;
  W = w; H = h; T = threads; blob = b; n = levels(w, h); matrix = with_unit;
  int32_t* t = places;
  auto placed = [&](int S, int s) { const int32_t* const at = t + 1; for (int y = -1; y <= S; y++) { int v; const int a = up_position(y, S, s, &v); *t++ = a * 256 + v; } return at; };
  for (int L = 0; L < n; L++) upy[L] = placed(h_(L + 2), h_(L + 3));
  upy431 = placed(h_(1), h_(2));
  for (int k = 0; k < NCONV; k++) if (!make_layer(layer[k], *b, k)) return false;
  for (int k = 0; k < NMATCH; k++) if (!make_matcher(matcher[k], *b, k)) return false;
  bool ok = make_up(up431, nullptr, w_(1), w_(2));
  for (int L = 0; L < n; L++) ok = make_up(up[L], nullptr, w_(L + 2), w_(L + 3)) && ok;
  Worker k;
  work_bytes = k.lay(nullptr, w_(1), w_(2));
  // Every block begins with the first-level caches full of another pass, and some passes make rows of their neighbours again: the
  // fewer blocks the better, as long as their rings fit. From 8 rows on the menu detection's memory has its place in the VTCM before
  // blocks get larger.
  spread = 0;
  auto largest = [&](bool in, int least) {
    kept_in_vtcm = in;
    for (rows = MOST_ROWS; rows >= least; rows--) { build(nullptr, nullptr); if (vneed <= vtcm_most) return true; }
    return false;
  };
  auto unit_fits = [&] {
    for (int k = 0; k < NCONV; k++) if (on_unit(k) && !unit_layer(k, nullptr)) return false;
    for (int i = first_way; i < NWAYS; i++) {
      way = WAYS[i]; kept_in_vtcm = way.kept_in; way.apart = way.apart && n > 1;
      build(nullptr, nullptr);
      if (vneed <= vtcm_most) return true;
    }
    return false;
  };
  if (matrix ? !unit_fits() : !largest(true, 8) && !largest(false, 4)) return false;
  for (spread = n; spread; spread--) { build(nullptr, nullptr); if (vneed <= vtcm_most) break; }   // the lines between the planes, if there is room
  if (!spread) build(nullptr, nullptr);
  return ok && feat[0][0].rs <= 32767 && connect() && dry_run();
}

inline void Pipe::place(uint8_t* vtcm, uint8_t* ddr) {
  vbase = vtcm; dbase = ddr;
  memset(vtcm, 0, vneed);
  build(vtcm, ddr);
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
  start(gen);
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
}
inline void Pipe::start(bool all) {  // all: with flow and blend
  stop = 0; finished = 0; lock = 0; blocks_run = 0;
  for (int u = 0; u < NUNIT; u++) { unclaimed[u] = 0; worth[u] = 1; }
  if (all && full.known) {           // (every worker waits for this: a copy takes a tenth of the time)
    if (!st[0].on) for (int i = 0; i < nst; i++) st[i].on = true;
    memcpy(turn, full.turn, (size_t)nst * sizeof *turn);
    memcpy(wait, full.wait, (size_t)full.waits * sizeof *wait);
    memcpy(open, full.open, sizeof open); memcpy(unclaimed, full.unclaimed, sizeof unclaimed);
    blocks_run = full.blocks;
    return;
  }
  memset(open, 0, sizeof open);
  for (int i = 0; i < nst; i++) {
    Stage& s = st[i]; Turn& t = turn[i];
    s.on = all || s.chain < CHA;
    t.next = t.done = s.on ? 0 : s.nblock; t.rows = s.on ? 0 : s.H; t.fin = 0;
    if (s.on) { unclaimed[s.unit] += s.nblock; blocks_run += s.nblock; }
  }
  for (int i = 0; i < nst; i++) if (look(i)) open[turn[i].bit >> 5] |= 1u << (i & 31);
  if (!all) return;
  memcpy(full.turn, turn, sizeof turn); memcpy(full.wait, wait, sizeof wait); memcpy(full.open, open, sizeof open);
  memcpy(full.unclaimed, unclaimed, sizeof unclaimed);
  full.blocks = blocks_run; full.known = true;
}
inline bool Pipe::end() {
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  const bool ok = !stop && finished == blocks_run;
  held = ok ? 1 : 0;
  if (!ok) { memset(kept.p - MARGIN, 0, (size_t)kept.h * kept.rs); memset(state.p - MARGIN, 0, (size_t)state.h * state.rs); }
  return ok;
}

// ---- who does what ---------------------------------------------------------------------------------------------------------
// (all of these with the lock held, or by one thread alone)
inline bool Pipe::look(int i) {      // stage i has a new next block: what does it wait for? True if for nothing
  Turn& t = turn[i];
  const bool none = t.next >= t.nblock;
  int y1 = (t.next + 1) * t.block, miss = none;
  if (y1 > t.H) y1 = t.H;
  for (int k = t.in; k < t.in + t.nin; k++) {
    Wait& w = wait[k];
    int want = (y1 * w.mul + w.add) >> w.shift;
    if (want > w.most) want = w.most;
    if (y1 <= w.free || none) want = 0;
    w.want = (int16_t)want;
    miss += turn[w.of].rows < want;
  }
  t.miss = (int16_t)miss;
  return !miss;
}
inline int Pipe::take(int i) {       // the next block of a stage that has one to make
  const int b = turn[i].next++;
  unclaimed[turn[i].unit]--;
  if (!look(i)) open[turn[i].bit >> 5] ^= 1u << (i & 31);   // (set until now. With &= ~ Clang 18 rotates by i without the & 31, and stage 64 never closes)
  return b;
}
// the first stage in the list that has a block for this unit; -1: none now, -2: none any more
inline int Pipe::claim(Unit u, int* block) {
  int i = -1;
  bool more = false;
  for (int w = 0; w < (nst + 31) >> 5 && !more; w++) {
    const uint32_t& o = open[u * OPEN + w];
    if (o && i < 0) *block = take(i = w * 32 + __builtin_ctz(o));
    more = o != 0;
  }
  __atomic_store_n(&worth[u], (int)(more || !unclaimed[u]), __ATOMIC_RELAXED);
  return i >= 0 ? i : unclaimed[u] ? -1 : -2;
}
inline void Pipe::finish(int i, int b) {
  Turn& t = turn[i];
  __atomic_store_n(&finished, finished + 1, __ATOMIC_RELAXED);
  t.fin |= 1u << (b - t.done);
  if (!(t.fin & 1)) return;
  while (t.fin & 1) { t.fin >>= 1; t.done++; }
  const int before = t.rows, now = t.done < t.nblock ? t.done * t.block : t.H;
  t.rows = (int16_t)now;
  for (int k = t.out; k < t.out + t.nout; k++) {
    const Wait& w = wait[from[k]];
    if (w.want <= before || w.want > now || --turn[w.to].miss) continue;
    open[turn[w.to].bit >> 5] |= 1u << (w.to & 31);
    __atomic_store_n(&worth[turn[w.to].unit], 1, __ATOMIC_RELAXED);
  }
}
// Hands in the block a worker has made (i < 0: none) and gives it the next one.
inline int Pipe::next_block(Unit u, int i, int* block) {
  if (i < 0 && !__atomic_load_n(&worth[u], __ATOMIC_RELAXED)) return -1;
  // (never an exchange here: Hexagon's store-conditional may succeed over the plain store that opened the lock meanwhile)
  for (int free = 0; !__atomic_compare_exchange_n(&lock, &free, 1, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED); free = 0) L4K::rest();
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  if (i >= 0) finish(i, *block);
  const int n = claim(u, block);
  __atomic_thread_fence(__ATOMIC_SEQ_CST);   // a block's rows are there before anyone learns that it is made
  __atomic_store_n(&lock, 0, __ATOMIC_RELEASE);
  return n;
}
// The rings are bounded queues between deterministic stages: whether they can lock up does not depend on the workers' timing.
// So one pass over the graph without the work, at open, shows that this flow size cannot.
inline bool Pipe::dry_run() {
  for (int k = 0; k < 2; k++) {      // without and with flow
    start(k);
    for (int before = -1; finished != before;) {
      before = finished;
      for (int u = 0, b, i; u < NUNIT; u++) while ((i = claim((Unit)u, &b)) >= 0) finish(i, b);
    }
    if (finished != blocks_run) return false;
  }
  cur = 0; held = 0;
  return true;
}

inline void Pipe::work(int id, Unit unit) {
  Worker k;
  if (unit == VECTOR) k.lay(works + work_bytes * (size_t)id, w_(1), w_(2));
  uint64_t since = 0;
  int seen = -1, i = -1, b = 0;
#ifdef L4_TRACE
  uint32_t asked = (uint32_t)ticks(); int looks = 0; nevent[id] = 0;
#endif
  for (;;) {
    if (__atomic_load_n(&stop, __ATOMIC_RELAXED)) return;
    i = next_block(unit, i, &b);
#ifdef L4_TRACE
    looks++;
#endif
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
    if (s.kind == KUNIT) run_unit(s, y0); else run(s, y0, y1, k);
    if (ticks) spent[id][slot(s)] += ticks() - t0;
#ifdef L4_TRACE
    if (nevent[id] < L4_TRACE) events[id][nevent[id]++] = {asked, (uint32_t)t0, (uint32_t)ticks(), (int16_t)i, (int16_t)b, looks};
    asked = (uint32_t)ticks(); looks = 0;
#endif
    seen = -1;
  }
}

// ---- the passes ------------------------------------------------------------------------------------------------------------
// a row of src enlarged; place: upy's for it. With a rim the rows outside src are zero, else its edge rows again
inline void Pipe::enlarged(const Img& src, int place, const UpX& u, bool rim, uint8_t* out, int ps) const {
  const int a = place >> 8;
  const uint8_t* ra = !rim ? row(src, clampi(a, 0, src.h - 1)) : src.top ? row(src, a) : at(src, a);          // (a sheet has its own rows of zeros)
  const uint8_t* rb = !rim ? row(src, clampi(a + 1, 0, src.h - 1)) : src.top ? row(src, a + 1) : at(src, a + 1);
  L4K::up_bytes(ra, rb, src.ps, place & 255, u, src.planes, rim, out, ps);
}
inline void Pipe::coarse_pairs(const Img& src, int place, const UpX& u, int shift, uint8_t* out, int ps) const {
  const int a = place >> 8;
  L4K::up_pairs(row(src, clampi(a, 0, src.h - 1)), row(src, clampi(a + 1, 0, src.h - 1)), place & 255, u, shift, out, ps);
}

// Row y of `planes` planes of a sheet for a vector pass to write: the first time round, and past the image, all of it is zeroed.
inline uint8_t* Pipe::phase_row(const Img& m, int y, int first, int planes, bool inside) const {
  uint8_t* r = hmx::sheet_row(m, y) + (ptrdiff_t)first * m.ps;
  if (y < m.ring || !inside) for (int g = 0; g < planes; g++) L4K::zero_row(r + (ptrdiff_t)g * m.ps - MARGIN, m.rs);
  return r;
}
inline void Pipe::run_unit(const Stage& s, int y) {
  Passes& q = passes[s.layer];
  if (!y) for (int k = 0; k < q.n; k++) {                         // the rings last held another level's rows
    const Img& m = q.pass[k].in; const int guard = m.ps - m.rs * m.ring;
    if (k) hmx::wipe(m.p - MARGIN - guard, (size_t)m.planes * m.ps + guard, wiped); else hmx::wipe_guards(m, wiped);
  }
  for (int k = 0; k < q.n; k++) hmx::conv_block(q.pass[k], y, s.block, wiped);
  hmx::settle();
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
  // row y of 418's output from its sheet of phases
  auto undealt = [&](const Img& m, int y, int w, uint8_t* out, int ps) {
    const uint8_t* const r = row(m, y >> 1) + (ptrdiff_t)(4 * (y & 1)) * m.ps;
    for (int g = 0; g < 2; g++) L4K::undeal_row(r + (ptrdiff_t)(2 + g) * m.ps, r + (ptrdiff_t)g * m.ps, w, out + g * ps);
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
      Rows out = fresh(s.out);
      for (int i = 0; i < rows; i++) {
        const uint8_t* now = k.roll.p;
        if (matrix) undealt(s.in, y0 + i, kept.w, k.roll.p, kept.ps); else now = row(s.in, y0 + i);
        L4K::still_row(matcher[M427], in + i, now, kept.ps, 2, kept.w, k.line.p, kept.ps);
        dealt(k.line.p, kept.ps, kept.w, 2, out.next(), s.out.ps);
      }
      break;
    }
    case KKEEP: {
      if (matrix) { for (int y = y0; y < y1; y++) undealt(s.in, y, kept.w, row(kept, y), kept.ps); break; }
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
      Rows out = matrix ? Rows(s.out, 0) : fresh(s.out);
      for (int y = y0; y < y1; y++) {
        if (y >= s.out.h) { phase_row(s.out, y, 0, 2, false); continue; }
        const int16_t* v[3];
        for (int dy = 0; dy < 3; dy++) v[dy] = (const int16_t*)at(state, 2 * y + dy - 1);
        L4K::state_sums(*blob, v, s.out.w, k.sums, k.step);
        L4K::conv_u8(layer[C428], in + 8 * (y - y0), matrix ? phase_row(s.out, y, 0, 2, true) : out.next(), s.out.ps, s.out.w, nullptr, 0, k.sums, k.step);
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
      const int planes = f == 1 ? 4 : matrix && f == 0 ? 3 : 2, ps = plane_stride(fixed.w);     // (the unit takes the ninth channel's plane as it is)
      const bool coarse = f < 2 && L + 1 < (f ? (n < B_LEVELS ? n : B_LEVELS) : n);
      Rows out = matrix ? Rows(s.out, 0) : fresh(s.out);
      for (int y = y0; y < y1; y++) {
        if (y >= fixed.h) { phase_row(s.out, y >> 1, 2 * planes * (y & 1), 2 * planes, false); continue; }
        const uint8_t* fl[2] = {nullptr, nullptr};
        if (f == 2) { fl[0] = row(flow[d][L], y); if (L < B_LEVELS) fl[1] = row(flow[2 + d][L], y); }
        else if (coarse) { coarse_pairs(flow[2 * f + d][L + 1], upy[L][y], up[L], 6, k.pairs.p, ps); fl[0] = k.pairs.p; }
        L4K::match_row(m, moved, fixed, fl, y, k.line.p, ps, k.gather);
        if (matrix) {
          uint8_t* const o = phase_row(s.out, y >> 1, 2 * planes * (y & 1), 2 * planes, true);
          for (int g = 0; g < planes; g++) L4K::deal_row(k.line.p + g * ps, fixed.w, o + (ptrdiff_t)(planes + g) * s.out.ps, o + (ptrdiff_t)g * s.out.ps);
          continue;
        }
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
        if (matrix && way.far && f == 1 && !L) L4K::copy_row(o, ps - MARGIN, row(beside[d], y));
        if (L == 0 && !c) L4K::half_row((const int16_t*)o, 2 * S, (uint16_t*)(io.flow[2 * f + d] + (size_t)y * pitch(S, 4)));
        if (L == 0 && c) L4K::halves_row((const int16_t*)o, S, (uint16_t*)(io.blend[d] + (size_t)y * pitch(S, 2)), (uint16_t*)(io.blend[2 + d] + (size_t)y * pitch(S, 2)));
        uint8_t* const t = above; above = here; here = below; below = t;
      }
      break;
    }
    case KDEAL: {                    // a level of the pyramid in 4 x 4 phases
      const int w = w_(L), h = h_(L), src = pitch(w, 4);
      L4K::fetch(io.mip[L] + (size_t)(4 * y0) * src, src, 4 * w, 4 * (y1 - y0));
      for (int y = 4 * y0; y < 4 * y1; y++) {
        uint8_t* o = phase_row(s.out, y >> 2, 4 * (y & 3), 4, y < h);
        if (y < h) L4K::deal4_row(io.mip[L] + (size_t)y * src, w, o, s.out.ps);
      }
      break;
    }
    case KSTORE:
      for (int y = y0; y < y1; y++) for (int g = 0; g < 4; g++) L4K::copy_row(row(s.in, y) + (ptrdiff_t)g * s.in.ps, plane_stride(s.in.w) - MARGIN, row(feat[cur][L], y) + g * feat[cur][L].ps);
      break;
    case K403:
      for (int y = y0; y < y1; y++) for (int o = 0; o < 2; o++) {
        if (s.dir != 2 && s.dir != o) continue;
        const Img& by = matrix && way.far ? beside[1 - o] : flow[3 - o][0];
        if (&by != &flow[3 - o][0] && y == y0) L4K::fetch(row(by, y0), by.rs, by.rs - MARGIN, y1 - y0);
        L4K::warp_row(blend[o][0], row(by, y), y, k.vals, k.gather);
        L4K::half_row(k.vals, blend[o][0].w, (uint16_t*)(io.moved[o] + (size_t)y * pitch(blend[o][0].w, 2)));
      }
      break;
    default: break;
  }
}

}  // namespace l4
