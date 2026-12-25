// SPDX-License-Identifier: GPL-3.0-or-later
// BacterIA's dispatch on this machine, with the worker pool itself (tf_pool.cpp) over POSIX threads and kernels that only
// keep count: every band's features come before any band's network, and a worker that gets no HVX ends the call with
// TF_ERR_HVX instead of leaving the others waiting. Then the state it keeps between frames, when memory runs out.
// bacteria_tasks.inc and bacteria_state.inc are those parts of tf_flow.cpp, cut out by run.sh.
#include <malloc.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include "tf_pool.cpp"

static int fail_mask, lock_calls;   // the n-th HVX lock fails when bit n is set

struct Start { void (*fn)(void*); void* arg; };
static pthread_t threads[64];
static unsigned nthreads;
static void* start_thread(void* p) {
  const Start s = *(Start*)p;
  free(p);
  s.fn(s.arg);
  return nullptr;
}
static_assert(sizeof(sem_t) <= sizeof(qurt_sem_t), "a semaphore fits");

extern "C" {
unsigned long long qurt_sysclock_get_hw_ticks() { static unsigned long long t; return __atomic_add_fetch(&t, 1, __ATOMIC_RELAXED); }
int qurt_thread_create(qurt_thread_t* id, qurt_thread_attr_t*, void (*fn)(void*), void* arg) {
  Start* s = (Start*)malloc(sizeof(Start));
  *s = {fn, arg};
  *id = nthreads;
  return pthread_create(&threads[nthreads++], nullptr, start_thread, s);
}
int qurt_thread_join(unsigned id, int*) { return pthread_join(threads[id], nullptr); }
void qurt_thread_exit(int) { pthread_exit(nullptr); }
qurt_thread_t qurt_thread_get_id() { return 1; }
int qurt_thread_get_priority(qurt_thread_t) { return 100; }
void qurt_sem_init_val(qurt_sem_t* s, unsigned short v) { sem_init((sem_t*)s, 0, v); }
void qurt_sem_destroy(qurt_sem_t* s) { sem_destroy((sem_t*)s); }
int qurt_sem_add(qurt_sem_t* s, unsigned n) { while (n--) sem_post((sem_t*)s); return 0; }
int qurt_sem_down(qurt_sem_t* s) { return sem_wait((sem_t*)s); }
int qurt_hvx_lock(qurt_hvx_mode_t) { return fail_mask >> __atomic_fetch_add(&lock_calls, 1, __ATOMIC_RELAXED) & 1; }
int qurt_hvx_unlock() { return 0; }
}

static constexpr int QH = 181, QW = 4;
static int pooled[QH], unpacked[QH], net[QH], early;
namespace tf_bac {
struct BacCtxV2 { int qh, qw; };
static void feature(int* count, int qy) { if (qy % 16 == 0) usleep(20); __atomic_add_fetch(&count[qy], 1, __ATOMIC_RELEASE); }
static void bac_v2_pool_qrow(BacCtxV2&, int qy) { feature(pooled, qy); }
static void bac_v2_unpack_tier1_split_qrow(BacCtxV2&, const uint8_t*, const uint8_t*, const uint8_t*, uint8_t*, int qy) { feature(unpacked, qy); }
static void bac_v2_cnn_band(BacCtxV2&, int y0, int y1, int) {
  for (int y = 0; y < QH; y++)
    if (!__atomic_load_n(&pooled[y], __ATOMIC_ACQUIRE) && !__atomic_load_n(&unpacked[y], __ATOMIC_ACQUIRE)) __atomic_store_n(&early, 1, __ATOMIC_RELAXED);
  for (int y = y0; y < y1; y++) __atomic_add_fetch(&net[y], 1, __ATOMIC_RELAXED);
}
static size_t bac_state_bytes(int w, int h) { return (size_t)w * h; }
}  // namespace tf_bac

struct tf_flow {
  tf_bac::BacCtxV2* bac_ctx;
  uint8_t *bac_h[2], *bac_prev_avg[2];
  int bac_w, bac_h_dim, bac_h_idx, bac_avg_idx, bac_w4_valid;
};
static int alloc_fails;   // the n-th allocation from here fails (0: none)
static void* state_alloc(size_t n) { return alloc_fails && --alloc_fails == 0 ? nullptr : tf_alloc(n); }

#include "bacteria_tasks.inc"
#define tf_alloc state_alloc
#include "bacteria_state.inc"
#undef tf_alloc

static int failures;
static void check(bool ok, const char* what, int tier, int workers, int mask) {
  if (!ok) { printf("FAIL: %s (tier %d, %d workers, failed locks 0x%x)\n", what, tier, workers, mask); failures++; }
}

static void dispatch(int tier, int workers, int hold, int mask) {
  static uint8_t img[QH * QW * 5], prev[QH * QW * 4], next[QH * QW * 4];
  memset(pooled, 0, sizeof pooled); memset(unpacked, 0, sizeof unpacked); memset(net, 0, sizeof net);
  early = 0; lock_calls = 0; fail_mask = mask;
  tf_pool p;
  check(tf_pool_init(&p, workers, hold, 0) == 0, "the pool opens", tier, workers, mask);
  tf_bac::BacCtxV2 ctx = {QH, QW};
  BacBandArgV2 a = {&ctx, nullptr, nullptr, nullptr, nullptr, workers, 0, 0};
  if (tier == 1) { a.rgbg = img; a.maxd = img + QH * QW * 4; a.prev_avg = prev; a.next_avg = next; }
  const int rc = tf_pool_run(&p, bac_fused_task, &a, 2 * workers);
  check(rc == (mask ? TF_ERR_HVX : 0), "the result", tier, workers, mask);
  const bool any = mask != (1 << workers) - 1;   // at least one worker has HVX: it does the others' share
  bool all = true;
  for (int y = 0; y < QH; y++) all = all && pooled[y] == (any && tier == 2) && unpacked[y] == (any && tier == 1) && net[y] == any;
  check(all, "every row once", tier, workers, mask);
  check(!early, "the features come first", tier, workers, mask);
  check((a.t_mid != 0) == any, "the time between the halves", tier, workers, mask);
  tf_pool_destroy(&p);
  nthreads = 0;
}

// A change of size whose n-th allocation fails, then the first size again: its buffers must all be there, at that size
static void state_after_failure(int n) {
  static tf_flow f;
  const int w = 640, h = 360, w2 = 320, h2 = 180;
  const size_t avg = (size_t)(w / 4) * (h / 4) * 4;
  bool ok = bac_ensure_state(&f, w, h, false) == 0;
  alloc_fails = n;
  ok = ok && bac_ensure_state(&f, w2, h2, false) == TF_ERR_NOMEM;
  alloc_fails = 0;
  ok = ok && bac_ensure_state(&f, w, h, false) == 0;
  for (int i = 0; i < 2 && ok; i++)
    ok = f.bac_h[i] && f.bac_prev_avg[i] && malloc_usable_size(f.bac_h[i]) >= (size_t)w * h && malloc_usable_size(f.bac_prev_avg[i]) >= avg;
  check(ok, "the state after a failed allocation", 0, 0, n);
  for (int i = 0; i < 2; i++) { free(f.bac_h[i]); free(f.bac_prev_avg[i]); }
  free(f.bac_ctx);
  f = {};
}

int main() {
  alarm(60);   // a call that never returns ends here
  for (int tier = 1; tier <= 2; tier++)
    for (int workers = 1; workers <= 4; workers++)
      for (int mask = 0; mask < 1 << workers; mask++)
        for (int hold = 0; hold < 2; hold++) dispatch(tier, workers, hold, mask);
  for (int n = 1; n <= 4; n++) state_after_failure(n);
  return failures != 0;
}
