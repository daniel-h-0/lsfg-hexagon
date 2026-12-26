// SPDX-License-Identifier: GPL-3.0-or-later
// TFE_PIPE_LSFG4 -- everything of LSFG 4 between the image pyramid and the generated frame, once for each game frame: the
// features, the two flows' networks, the blend and the menu mask. The passes and their order are kernels/l4_pipe.h, the vector
// code l4_hvx.h and l4_asm.h, the matrix unit's l4_hmx.h; this file owns the memory, the unit and the frame's images, and chooses
// between the pipeline's two graphs.
#ifdef __hexagon__
#define L4_ASM
#endif
#include "tf_engine.h"
#include "tf_lsfg4.h"
#include "tf_unit.h"
#include "l4_pipe.h"

#ifndef L4_PATIENCE
#define L4_PATIENCE (TF_TICK_HZ / 4)   // no block finished for a quarter of a second: a worker is missing
#endif
struct l4_room { void* p; };           // (no C++ library here to declare the usual one)
inline void* operator new(decltype(sizeof 0), l4_room r) noexcept { return r.p; }

struct tf_lsfg4 {
  l4::Pipe pipe;
  l4::Blob blob;
  tf_vtcm vtcm;
  tf_unit unit;
  uint8_t* ddr;
  int w, h, asked, threads;          // vector workers: asked for, and those of the graph in place
  int matrix, left;                  // TFL_UNIT_*, and how often a frame went on without the unit
};

namespace {
uint64_t clock_now() { return tf_ticks(); }

// The parameter file comes from the app's process: nothing in it may make the kernels leave their arithmetic. (Sizes and
// shapes are the engine's own, l4_spec.h; the file's copies of them must agree.)
bool blob_ok(const l4::Blob& b, int bytes) {
  using namespace l4;
  if (memcmp(b.magic, "TFL4", 4) || b.version != 1 || b.bytes != bytes) return false;
  if (b.k426 < 0 || b.k426 > 32767 || b.sh428 < 1 || b.sh428 > 24) return false;
  for (int o = 0; o < 8; o++) {      // 428's sums of 16-bit values stay in 32 bits
    int64_t s = 1ll << (b.sh428 - 1);
    for (int k = 0; k < 9; k++) s += 32768ll * (b.w428[o][k] < 0 ? -b.w428[o][k] : b.w428[o][k]);
    if (s > 0x7FFFFFFF) return false;
  }
  for (int k = 0; k < NMATCH; k++) {
    const MatchParams& m = b.match[k]; const Search& s = MATCH_SHAPE[k];
    if (m.r != s.r || m.nsearch != s.nsearch || m.cout != s.cout || m.R < 1 || m.R > 15) return false;
  }
  for (int k = 0; k < NCONV; k++) if (b.conv[k].cout != CONV_SHAPE[k].cout || b.conv[k].R < 1 || b.conv[k].R > 15) return false;
  return true;
}
// (by the task's number, not the pool worker's: the pool may have more workers than the pipeline has rooms for, and a worker
// that takes a second task finds the frame done)
void work(void* arg, int task, int) { ((tf_lsfg4*)arg)->pipe.work(task); }
void unit_work(void* arg) { tf_lsfg4* f = (tf_lsfg4*)arg; f->pipe.work(f->threads, l4::MATRIX); }

// The vector units' graph. Each worker has a room of its own in the VTCM: rather fewer workers than no frame at this size
bool plan_vectors(tf_lsfg4* f) {
  for (f->threads = f->asked; f->threads > 0; f->threads--) if (f->pipe.plan(f->w, f->h, f->threads, &f->blob, f->vtcm.size)) return true;
  return false;
}
// The rest of the frames without the matrix unit. The kept features and menus lie elsewhere in the other graph: history starts anew
void leave_unit(tf_lsfg4* f, int why) {
  f->matrix = why; f->left++;
  plan_vectors(f);                   // (it had room at the open)
  f->pipe.place((uint8_t*)f->vtcm.ptr, f->ddr);
}
}  // namespace

extern "C" int tf_lsfg4_open(tf_lsfg4** out, const int* cfg, int flags, const uint8_t* blob, int nblob, int64_t* info, int ninfo) {
  *out = nullptr;
  if (!blob || nblob != (int)sizeof(l4::Blob) || ninfo < 12) return TF_ERR_ARGS;
  void* mem = tf_alloc(sizeof(tf_lsfg4));
  if (!mem) return TF_ERR_NOMEM;
  tf_lsfg4* f = new (l4_room{mem}) tf_lsfg4();
  memcpy(&f->blob, blob, sizeof f->blob);
  f->w = cfg[TFE_CFG_W]; f->h = cfg[TFE_CFG_H]; f->asked = cfg[TFE_CFG_THREADS];
  if (!blob_ok(f->blob, nblob) || f->w < 32 || f->h < 32) { tf_lsfg4_close(f); return TF_ERR_ARGS; }
  // the matrix unit is asked for only when its graph has room beside all the vector workers asked for
  auto plan_unit = [&](size_t vtcm) { return f->pipe.plan(f->w, f->h, f->asked, &f->blob, vtcm, true); };
  const uint32_t cap = (uint32_t)cfg[TFE_CFG_VTCM_BYTES];
  f->matrix = flags & TFE_FLAG_VECTOR_ONLY ? TFL_UNIT_UNWANTED : !tf_unit_known() ? TFL_UNIT_UNKNOWN : !plan_unit(cap ? cap : 8u << 20) ? TFL_UNIT_NO_ROOM : TFL_UNIT_USED;
  f->vtcm.unit = f->matrix == TFL_UNIT_USED;
  const int rc = tf_frame_vtcm_acquire(&f->vtcm, cap);
  if (rc) { tf_lsfg4_close(f); return rc; }
  if (f->matrix == TFL_UNIT_USED && (!f->vtcm.unit || tf_unit_init(&f->unit, f->vtcm.ctx))) f->matrix = TFL_UNIT_NOT_GRANTED;
  // both graphs' memory, for the day the unit is refused
  if (!plan_vectors(f)) { tf_lsfg4_close(f); return TF_ERR_NOMEM; }
  size_t ddr = f->pipe.ddr_bytes();
  if (f->matrix == TFL_UNIT_USED) {
    if (plan_unit(f->vtcm.size)) f->threads = f->asked; else { f->matrix = TFL_UNIT_NO_ROOM; plan_vectors(f); }
    if (f->pipe.ddr_bytes() > ddr) ddr = f->pipe.ddr_bytes();
  }
  f->ddr = (uint8_t*)tf_alloc(ddr);
  if (!f->ddr) { tf_lsfg4_close(f); return TF_ERR_NOMEM; }
  f->pipe.place((uint8_t*)f->vtcm.ptr, f->ddr);
  f->pipe.ticks = clock_now;
  f->pipe.patience = L4_PATIENCE;
  info[5] = f->matrix; info[8] = f->vtcm.size; info[9] = (int64_t)f->pipe.vtcm_bytes(); info[10] = (int64_t)f->pipe.ddr_bytes();
  info[11] = f->pipe.level_count() | f->threads << 8;
  *out = f;
  return 0;
}

extern "C" int tf_lsfg4_run(tf_lsfg4* f, tf_engine* e, const uint8_t* in, int in_len, uint8_t* out, int out_len, const int* offs, int noffs,
                            int flags, int64_t* st, int nst) {
  using namespace l4;
  if (!offs || noffs < TFL_OFFS_N || !st || nst < TFF_ST_N || (flags & ~TFR_RESET)) return TF_ERR_ARGS;
  for (int i = 0; i < nst; i++) st[i] = 0;
  // every image inside its buffer, its first row (and so every row) on a vector's boundary
  bool ok = true;
  auto place = [&](const uint8_t* base, int len, int off, int w, int h, int bytes) {
    ok = ok && base && off >= 0 && (int64_t)off + (int64_t)pitch(w, bytes) * h <= len && !((uintptr_t)(base + off) & 127);
    return ok ? (uint8_t*)base + off : nullptr;
  };
  Io io = {};
  for (int L = 0; L < f->pipe.level_count(); L++) io.mip[L] = place(in, in_len, offs[TFL_OFF_MIP0 + L], half(f->w, L), half(f->h, L), 4);
  const int w2 = half(f->w, 2), h2 = half(f->h, 2);
  for (int k = 0; k < 4; k++) io.flow[k] = place(out, out_len, offs[TFL_OFF_FLOW + k], w2, h2, 4);
  for (int k = 0; k < 4; k++) io.blend[k] = place(out, out_len, offs[TFL_OFF_BLEND + k], w2, h2, 2);
  for (int k = 0; k < 2; k++) io.moved[k] = place(out, out_len, offs[TFL_OFF_MOVED + k], w2, h2, 2);
  io.mask = place(out, out_len, offs[TFL_OFF_MASK], half(f->w, 1), half(f->h, 1), 1);
  if (!ok) return TF_ERR_ARGS;

  const uint64_t t0 = tf_ticks(), c0 = tf_pcycles();
  memset(f->pipe.spent, 0, sizeof f->pipe.spent);
  f->pipe.begin(io, (flags & TFR_RESET) != 0);
  // the unit's worker first: whether there is one decides the graph
  if (f->matrix == TFL_UNIT_USED) {
    if (const int no = tf_unit_start(&f->unit, unit_work, f)) {
      leave_unit(f, no == TF_ERR_THREAD ? TFL_UNIT_LATE : TFL_UNIT_REFUSED);
      f->pipe.begin(io, true);
    }
    st[TFL_ST_UNIT_LOCK] = (int64_t)f->unit.lock_ticks;
  }
  const bool unit = f->matrix == TFL_UNIT_USED;
  int rc = tf_pool_run(&e->pool, work, f, f->threads);
  if (unit) { f->pipe.back(VECTOR); tf_unit_wait(&f->unit); }
  const bool done = f->pipe.end();     // (after a frame that failed, the next one starts afresh)
  if (rc == TF_ERR_HVX) st[TFF_ST_HVX_FAIL] = 1;
  if (!rc && !done) rc = TF_ERR_THREAD;
  int64_t busy = 0;
  for (int k = 0; k < f->threads; k++) for (int s = 0; s < NSLOT; s++) { st[TFL_ST_PASS0 + s] += (int64_t)f->pipe.spent[k][s]; busy += (int64_t)f->pipe.spent[k][s]; }
  if (unit) for (int s = 0; s < NSLOT; s++) { const int64_t t = (int64_t)f->pipe.spent[f->threads][s]; st[TFL_ST_PASS0 + s] += t; st[TFL_ST_UNIT_TICKS] += t; }
  static_assert(TFL_ST_PASS0 + NSLOT <= TFR_ST_RAN, "the passes' statistics");
  st[TFF_ST_TOTAL] = (int64_t)(tf_ticks() - t0);
  st[TFF_ST_PCYCLES] = (int64_t)(tf_pcycles() - c0);
  st[TFR_ST_RAN] = !rc && f->pipe.generated();
  st[TFR_ST_HISTORY] = done;
  st[TFR_ST_IDLE] = st[TFF_ST_TOTAL] * f->threads - busy;
  st[TFR_ST_TASKS] = f->pipe.blocks_run;
  st[TFL_ST_UNIT] = f->matrix;
  if (unit && !done) leave_unit(f, TFL_UNIT_FAILED);   // whoever was missing: with one worker less there is one less to miss
  st[TFL_ST_UNIT_LEFT] = f->left;
  return rc;
}

extern "C" void tf_lsfg4_close(tf_lsfg4* f) {
  if (!f) return;
  tf_unit_destroy(&f->unit);           // (it may not have the unit locked when that is given back)
  tf_vtcm_release(&f->vtcm);
  if (f->ddr) free(f->ddr);
  free(f);
}
