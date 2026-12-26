// SPDX-License-Identifier: GPL-3.0-or-later
// The DSP's side of tests/test_l4.c: the engine's own sources (the remote calls, the engine, LSFG 4's pipeline) on this machine, with
// stand-ins for the DSP's system: threads, the resource and power managers, mapped descriptors. LSFG 3.1's flow is absent. The kernels are the plain C++ ones, or
// with __HVX__ the vector ones through the SDK's emulation (tests/run.sh).
#include <malloc.h>
#include <semaphore.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <vector>
extern "C" int dsp_unit_wait_us;
#define TF_UNIT_WAIT_US __atomic_load_n(&dsp_unit_wait_us, __ATOMIC_RELAXED)
#define L4_PATIENCE (TF_TICK_HZ * 30)   // (a loaded machine is not a missing worker)
#include "thorflow_dsp.cpp"
#include "tf_engine.cpp"
#include "tf_power.cpp"
#include "tf_unit.cpp"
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
int dsp_arch = 0x73;          // the processor
int dsp_unit_no;              // where the matrix unit is refused: UNIT_ATTRIBUTE .. UNIT_LOCK (tests/test_l4.c)
int dsp_unit_lock_no;         // UNIT_LOCK, UNIT_SLOW: which lock from now on (1: the next one)
int dsp_unit_wait_us = 20000000;   // (nor a unit that does not answer: only the slow lock makes this short)
int dsp_unit_locks, dsp_unit_votes, dsp_unit_asked;   // how often it was locked, powered and asked for
int dsp_unit_wrong;           // calls in an order that would hang the DSP, or leave it something
int dsp_live_vtcm, dsp_live_pools, dsp_live_maps, dsp_live_votes;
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
// ---- the power manager: the matrix unit's vote (request 13), a client at a time
enum { UNIT_ATTRIBUTE = 1, UNIT_VOTE, UNIT_ACQUIRE, UNIT_THREAD, UNIT_LOCK, UNIT_SLOW };
static std::mutex sys;
static std::set<void*> powered;
static struct { void* p; bool unit, locked; } lease[4];     // by context less one
static bool unit_leased() { for (auto& l : lease) if (l.p && l.unit) return true; return false; }
int tf_sys_power_set(void* client, void* request) {
  const uint32_t* q = (const uint32_t*)request;
  std::lock_guard<std::mutex> g(sys);
  if (q[0] != 13) return 0;
  if (q[2]) { if (dsp_unit_no == UNIT_VOTE) return -1; dsp_unit_votes++; powered.insert(client); }
  else { powered.erase(client); if (powered.empty() && unit_leased()) dsp_unit_wrong++; }
  dsp_live_votes = (int)powered.size();
  return 0;
}
// ---- the resource manager
static struct { unsigned size; bool unit; void* p; } request;   // (one engine opens at a time)
int compute_resource_attr_init(compute_res_attr_t*) { request = {}; return 0; }
int compute_resource_attr_set_vtcm_param(compute_res_attr_t*, unsigned size, unsigned char) { request.size = size; return 0; }
int compute_resource_attr_set_hmx_param(compute_res_attr_t*, unsigned char on) { request.unit = on; dsp_unit_asked++; return dsp_unit_no == UNIT_ATTRIBUTE ? -1 : 0; }
int compute_resource_query_VTCM(unsigned, unsigned* total, void*, unsigned* avail, void*) { *total = *avail = (unsigned)dsp_vtcm_mb << 20; return 0; }
unsigned compute_resource_acquire(compute_res_attr_t*, unsigned) {
  std::lock_guard<std::mutex> g(sys);
  if (request.unit && powered.empty()) dsp_unit_wrong++;
  if (request.size > (unsigned)dsp_vtcm_mb << 20 || (request.unit && (dsp_unit_no == UNIT_ACQUIRE || unit_leased()))) return 0;
  for (unsigned i = 0; i < 4; i++) if (!lease[i].p) {
    request.p = memalign(1u << 20, request.size);
    memset(request.p, 0xA5, request.size);     // (what the last user left)
    lease[i] = {request.p, request.unit, false}; dsp_live_vtcm++;
    return i + 1;
  }
  return 0;
}
void* compute_resource_attr_get_vtcm_ptr(compute_res_attr_t*) { return request.p; }
int compute_resource_release(unsigned ctx) {
  std::lock_guard<std::mutex> g(sys);
  if (ctx < 1 || ctx > 4 || !lease[ctx - 1].p || lease[ctx - 1].locked || (lease[ctx - 1].unit && powered.empty())) { dsp_unit_wrong++; return -1; }
  free(lease[ctx - 1].p); lease[ctx - 1].p = nullptr; dsp_live_vtcm--;
  return 0;
}
int compute_resource_hmx_lock(unsigned ctx) {
  int no = 0;
  {
    std::lock_guard<std::mutex> g(sys);
    if (powered.empty() || ctx < 1 || ctx > 4 || !lease[ctx - 1].p || !lease[ctx - 1].unit || lease[ctx - 1].locked) { dsp_unit_wrong++; return -1; }
    if ((dsp_unit_no == UNIT_LOCK || dsp_unit_no == UNIT_SLOW) && --dsp_unit_lock_no <= 0) no = dsp_unit_no;
    if (no == UNIT_LOCK) return -1;
  }
  if (no) { __atomic_store_n(&dsp_unit_wait_us, 1000, __ATOMIC_RELAXED); usleep(100000); }
  std::lock_guard<std::mutex> g(sys);
  if (powered.empty() || !lease[ctx - 1].p) { dsp_unit_wrong++; return -1; }
  lease[ctx - 1].locked = true; dsp_unit_locks++;
  return 0;
}
int compute_resource_hmx_unlock(unsigned ctx) {
  std::lock_guard<std::mutex> g(sys);
  if (powered.empty() || !lease[ctx - 1].locked) dsp_unit_wrong++;
  lease[ctx - 1].locked = false;
  return 0;
}
// ---- threads
int qurt_sysenv_get_arch_version(qurt_arch_version_t* v) { v->arch_version = 0x8c00u | (unsigned)dsp_arch; return 0; }
static std::map<unsigned, std::thread> threads;
int qurt_thread_create(qurt_thread_t* id, qurt_thread_attr_t*, void (*entry)(void*), void* arg) {
  static unsigned next;
  std::lock_guard<std::mutex> g(sys);
  if (dsp_unit_no == UNIT_THREAD) return -1;
  threads[*id = ++next] = std::thread(entry, arg);
  return 0;
}
int qurt_thread_join(unsigned id, int*) {
  std::unique_lock<std::mutex> g(sys);
  std::thread t = std::move(threads[id]);
  threads.erase(id);
  g.unlock();
  t.join();
  return 0;
}
void qurt_thread_exit(int) {}                // (the last thing a thread does)
qurt_thread_t qurt_thread_get_id(void) { return 0; }
int qurt_thread_get_priority(qurt_thread_t) { return 100; }
static_assert(sizeof(sem_t) <= sizeof(qurt_sem_t), "a semaphore's room");
void qurt_sem_init_val(qurt_sem_t* s, unsigned short v) { sem_init((sem_t*)s, 0, v); }
void qurt_sem_destroy(qurt_sem_t* s) { sem_destroy((sem_t*)s); }
int qurt_sem_add(qurt_sem_t* s, unsigned n) { while (n--) sem_post((sem_t*)s); return 0; }
int qurt_sem_down(qurt_sem_t* s) { while (sem_wait((sem_t*)s)) {} return 0; }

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
