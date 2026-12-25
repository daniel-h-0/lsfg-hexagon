// SPDX-License-Identifier: GPL-3.0-or-later
// The DSP's side of tests/test_l4.c: the engine's own sources (the remote calls, the engine, LSFG 4's pipeline with its kernels in
// plain C++) on this machine, with stand-ins for the DSP's system: threads, VTCM, mapped descriptors. LSFG 3.1's flow is absent.
#include <malloc.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <thread>
#include <vector>
#include "thorflow_dsp.cpp"
#include "tf_engine.cpp"
#define L4K l4::ref
#include "tf_lsfg4.cpp"

extern "C" {
// what the test sets and reads
int dsp_vtcm_mb = 8;          // the VTCM there is
int dsp_threads_absent = 0;   // that many of a dispatch's tasks are never run (a worker that does not come)
int dsp_hvx = 4;              // the vector contexts the library reports
int dsp_slow_ms = 0;          // what a dispatch takes besides its work
int dsp_workers;              // the tasks of the last dispatch
int dsp_live_vtcm, dsp_live_pools, dsp_live_maps;
struct { uintptr_t p; size_t n; } dsp_read, dsp_wrote;   // the last lines dropped before a call, and written back after it

int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t n, qurt_mem_cache_op_t op, qurt_mem_cache_type_t) {
  if (op == QURT_MEM_CACHE_FLUSH) { dsp_wrote.p = a; dsp_wrote.n = n; } else { dsp_read.p = a; dsp_read.n = n; }
  return 0;
}
unsigned long long qurt_sysclock_get_hw_ticks(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (unsigned long long)t.tv_sec * 19200000ull + (unsigned long long)t.tv_nsec * 12 / 625;
}
unsigned long long qurt_get_core_pcycles(void) { return qurt_sysclock_get_hw_ticks(); }
static struct { int fd; void* p; size_t n; } maps[8] = {{-1, 0, 0}, {-1, 0, 0}, {-1, 0, 0}, {-1, 0, 0}, {-1, 0, 0}, {-1, 0, 0}, {-1, 0, 0}, {-1, 0, 0}};
int HAP_mmap_get(int fd, void** address, void* physical) {   // at an address of its own, as on the DSP
  const off_t n = lseek(fd, 0, SEEK_END);
  for (auto& m : maps) if (m.fd < 0 && n > 0) {
    m.p = mmap(nullptr, (size_t)n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (m.p == MAP_FAILED) return AEE_EBADPARM;
    m.fd = fd; m.n = (size_t)n; *address = m.p; dsp_live_maps++;
    memset(physical, 0, 8);
    return 0;
  }
  return AEE_EBADPARM;
}
int HAP_mmap_put(int fd) {
  for (auto& m : maps) if (m.fd == fd) { munmap(m.p, m.n); m.fd = -1; dsp_live_maps--; return 0; }
  return AEE_EBADPARM;
}
int tf_vtcm_acquire(tf_vtcm*, unsigned int, unsigned int) { return TF_ERR_VTCM; }
int tf_frame_vtcm_acquire(tf_vtcm* v, uint32_t cap) {
  const uint32_t mb = 1u << 20, most = cap ? cap : 8 * mb, n = (uint32_t)dsp_vtcm_mb * mb < most ? (uint32_t)dsp_vtcm_mb * mb : most;
  if (n < 4 * mb) return TF_ERR_VTCM;
  v->size = n >= 8 * mb ? 8 * mb : 4 * mb;
  v->ptr = memalign(1u << 20, v->size);
  memset(v->ptr, 0xA5, v->size);     // (what the last user left)
  v->ctx = 1; dsp_live_vtcm++;
  return 0;
}
int tf_vtcm_release(tf_vtcm* v) { if (v->ctx) { free(v->ptr); v->ctx = 0; v->ptr = nullptr; dsp_live_vtcm--; } return 0; }
int tf_power(void*, int, int64_t* rc) { if (rc) memset(rc, 0, 5 * sizeof *rc); return 0; }
int tf_bench_run(tf_session*, int id, const int*, int, int64_t* res, int nres) {
  if (nres < 16) return AEE_EBADPARM;
  memset(res, 0, 16 * sizeof *res);
  if (id == 0) { res[0] = dsp_hvx << 8; res[2] = dsp_vtcm_mb << 20; res[3] = res[2]; }
  return 0;
}
int tf_pool_init(tf_pool* p, int n, int, uint32_t) { p->n = n; dsp_live_pools++; return 0; }
int tf_pool_run(tf_pool* p, tf_task_fn fn, void* arg, int n) {
  std::vector<std::thread> t;
  volatile int next = 0;
  dsp_workers = n;
  usleep((useconds_t)dsp_slow_ms * 1000);
  n -= dsp_threads_absent;
  for (int k = 0; k < p->n; k++) t.emplace_back([&, k] { for (int i; (i = __atomic_fetch_add(&next, 1, __ATOMIC_RELAXED)) < n;) fn(arg, i, p->n - 1 - k); });
  for (auto& x : t) x.join();
  return 0;
}
void tf_pool_destroy(tf_pool* p) { if (p->n) dsp_live_pools--; p->n = 0; }
void tf_k_upsample2x_rows(const void*, int, int, const tf_ctx*) {}
int tf_flow_open(tf_flow**, const int*, const uint8_t*, int, int64_t*, int) { return AEE_EUNSUPPORTED; }
int tf_flow_run(tf_flow*, tf_engine*, const uint8_t*, int, uint8_t*, int, const int*, int, int, int64_t*, int) { return AEE_EUNSUPPORTED; }
int tf_flow_run_frame(tf_flow*, tf_engine*, const uint8_t*, int, uint8_t*, int, const int*, int, int, int64_t*, int) { return AEE_EUNSUPPORTED; }
int tf_flow_run_frame_gen_ex(tf_flow*, tf_engine*, const uint8_t*, int, const uint8_t*, int, uint8_t*, int, int, int, uint32_t, int, int, uint8_t*, int,
                             int64_t*, int, int*) { return AEE_EUNSUPPORTED; }
void tf_flow_close(tf_flow*) {}

// ---- the pipeline on its own, one worker, all the memory it wants: what the calls' results must be
static l4::Pipe* ref_pipe;
static l4::Blob ref_blob;
static uint8_t *ref_v, *ref_d;
void ref_close(void) { delete ref_pipe; free(ref_v); free(ref_d); ref_pipe = nullptr; ref_v = ref_d = nullptr; }
int ref_open(const void* blob, int w, int h) {   // the pyramid's levels, 0: refused
  ref_close();
  memcpy(&ref_blob, blob, sizeof ref_blob);
  ref_pipe = new l4::Pipe();
  if (!ref_pipe->plan(w, h, 1, &ref_blob, (size_t)64 << 20)) return 0;
  ref_v = (uint8_t*)memalign(4096, ref_pipe->vtcm_bytes()); ref_d = (uint8_t*)memalign(4096, ref_pipe->ddr_bytes() + 128);
  ref_pipe->place(ref_v, ref_d);
  return ref_pipe->level_count();
}
int ref_frame(const uint8_t* const* mip, uint8_t* const* out, int reset) {   // 1: with the flows and blends
  l4::Io io = {};
  for (int l = 0; l < ref_pipe->level_count(); l++) io.mip[l] = mip[l];
  for (int k = 0; k < 4; k++) { io.flow[k] = out[k]; io.blend[k] = out[4 + k]; }
  io.moved[0] = out[8]; io.moved[1] = out[9]; io.mask = out[10];
  ref_pipe->begin(io, reset != 0);
  ref_pipe->work(0);
  return ref_pipe->end() ? ref_pipe->generated() : -1;
}

// Parameters without a DLL: random ones that keep the features and flows inside their ranges, so that a picture still shows
int made_up_blob(void* to, uint32_t seed) {
  using namespace l4;
  static Blob b;
  memset(&b, 0, sizeof b);
  uint64_t s = seed * 2654435761ull + 88172645463325252ull;
  auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); };
  auto in = [&](int lo, int hi) { return lo + (int)(rnd() % (uint32_t)(hi - lo + 1)); };
  memcpy(b.magic, "TFL4", 4); b.version = 1; b.bytes = (int32_t)sizeof b;
  for (int k = 0; k < NCONV; k++) {
    ConvParams& c = b.conv[k];
    c.cout = CONV_SHAPE[k].cout; c.R = 6;
    for (int o = 0; o < c.cout; o++) {
      for (int i = 0; i < 36 * 4; i++) ((int8_t*)(c.w + o * 36))[i] = (int8_t)in(-20, 20);
      c.bias[o] = in(0, 40000); c.M[o] = in(1 << 30, 0x7FFFFFFF);
    }
  }
  for (int k = 0; k < NMATCH; k++) {
    MatchParams& m = b.match[k];
    m.r = MATCH_SHAPE[k].r; m.nsearch = MATCH_SHAPE[k].nsearch; m.cout = MATCH_SHAPE[k].cout; m.R = 5;
    for (size_t i = 0; i < sizeof m.w; i++) ((int8_t*)m.w)[i] = (int8_t)in(-15, 15);
    for (int o = 0; o < 16; o++) { m.bias[o] = in(0, 20000); m.M[o] = in(1 << 30, 0x7FFFFFFF); }
  }
  b.k426 = 600; b.sh428 = 8;
  for (int o = 0; o < 8; o++) for (int i = 0; i < 9; i++) b.w428[o][i] = (int16_t)in(-300, 300);
  for (size_t i = 0; i < sizeof b.w420; i++) ((int8_t*)b.w420)[i] = (int8_t)in(-20, 20);
  memcpy(to, &b, sizeof b);
  return (int)sizeof b;
}
void spoil_blob(void* blob, int how) {   // what the engine must refuse
  l4::Blob& b = *(l4::Blob*)blob;
  switch (how) {
    case 0: b.magic[0] = 'X'; break;
    case 1: b.version = 2; break;
    case 2: b.bytes--; break;
    case 3: b.conv[3].R = 0; break;
    case 4: b.conv[l4::NCONV - 1].cout ^= 1; break;
    case 5: b.match[1].nsearch++; break;
    case 6: b.match[0].R = 40; break;
    case 7: b.sh428 = 0; break;
    case 8: for (auto& w : b.w428) for (auto& v : w) v = 32767; break;
    default: b.k426 = -1; break;
  }
}
}
