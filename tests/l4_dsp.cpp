// SPDX-License-Identifier: GPL-3.0-or-later
// The DSP's side of tests/test_l4.c: the engine's own sources (the remote calls, the engine, LSFG 4's pipeline) on this machine, with
// stand-ins for the DSP's system: threads, VTCM, mapped descriptors. LSFG 3.1's flow is absent. The kernels are the plain C++ ones, or
// with __HVX__ the vector ones through the SDK's emulation (tests/run.sh).
#include <malloc.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <thread>
#include <vector>
#include "thorflow_dsp.cpp"
#include "tf_engine.cpp"
#ifndef __HVX__
#define L4K l4::ref
#endif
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
}
