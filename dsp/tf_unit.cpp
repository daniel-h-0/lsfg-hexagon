// SPDX-License-Identifier: GPL-3.0-or-later
// The matrix unit's thread (see tf_unit.h).
#include "tf_unit.h"
#include "tf_common.h"

#ifndef TF_NO_MATRIX_UNIT
namespace {

enum { ASKED = 1, HAS, REFUSED, LEFT };   // LEFT: the caller has gone on without the unit

void unit_main(void* a) {
  tf_unit* u = (tf_unit*)a;
  for (;;) {
    qurt_sem_down(&u->go);
    if (__atomic_load_n(&u->quit, __ATOMIC_RELAXED)) break;
    const bool locked = HAP_compute_res_hmx_lock(u->ctx) == 0;
    int asked = ASKED;
    const bool heard = __atomic_compare_exchange_n(&u->state, &asked, locked ? HAS : REFUSED, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    if (locked) {
      if (heard) u->fn(u->arg);
      HAP_compute_res_hmx_unlock(u->ctx);
      if (heard) qurt_sem_up(&u->done);
    }
  }
  qurt_thread_exit(0);
}

}  // namespace

extern "C" int tf_unit_known(void) {
  qurt_arch_version_t v = {0};
  return qurt_sysenv_get_arch_version && qurt_sysenv_get_arch_version(&v) == QURT_EOK && (v.arch_version & 255) == 0x73;
}

extern "C" int tf_unit_init(tf_unit* u, unsigned int ctx) {
  memset(u, 0, sizeof(*u));
  const int stack = 64 * 1024;
  u->ctx = ctx;
  u->stack = tf_alloc(stack);
  if (!u->stack) return TF_ERR_NOMEM;
  qurt_sem_init_val(&u->go, 0);
  qurt_sem_init_val(&u->done, 0);
  const int prio = qurt_thread_get_priority(qurt_thread_get_id());
  qurt_thread_attr_t attr;
  qurt_thread_attr_init(&attr);
  qurt_thread_attr_set_name(&attr, "tfunit");
  qurt_thread_attr_set_stack_addr(&attr, u->stack);
  qurt_thread_attr_set_stack_size(&attr, stack);
  qurt_thread_attr_set_priority(&attr, prio > 1 ? prio - 1 : prio);   // (the pool's workers' priority)
  u->up = qurt_thread_create(&u->tid, &attr, unit_main, u) == QURT_EOK;
  if (!u->up) tf_unit_destroy(u);
  return u->up ? 0 : TF_ERR_THREAD;
}

extern "C" int tf_unit_start(tf_unit* u, void (*fn)(void* arg), void* arg) {
  if (!u->up || __atomic_load_n(&u->state, __ATOMIC_RELAXED) == LEFT) return TF_ERR_STATE;
  u->fn = fn; u->arg = arg;
  const uint64_t t0 = tf_ticks();
  __atomic_store_n(&u->state, ASKED, __ATOMIC_RELEASE);
  qurt_sem_up(&u->go);
  for (;;) {
    int now = __atomic_load_n(&u->state, __ATOMIC_ACQUIRE);
    u->lock_ticks = tf_ticks() - t0;
    if (now == ASKED && u->lock_ticks > TF_TICK_HZ / 1000000 * TF_UNIT_WAIT_US &&
        __atomic_compare_exchange_n(&u->state, &now, LEFT, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return TF_ERR_THREAD;
    if (now == HAS) return 0;
    if (now == REFUSED) return TF_ERR_STATE;
    tf_pause();
  }
}

extern "C" void tf_unit_wait(tf_unit* u) { qurt_sem_down(&u->done); }

extern "C" void tf_unit_destroy(tf_unit* u) {
  if (!u->stack) return;
  if (u->up) {
    int st;
    __atomic_store_n(&u->quit, 1, __ATOMIC_RELAXED);
    qurt_sem_up(&u->go);
    qurt_thread_join(u->tid, &st);
  }
  qurt_sem_destroy(&u->go);
  qurt_sem_destroy(&u->done);
  free(u->stack);
  u->stack = nullptr; u->up = 0;
}
#else
extern "C" int tf_unit_known(void) { return 0; }
extern "C" int tf_unit_init(tf_unit*, unsigned int) { return TF_ERR_STATE; }
extern "C" int tf_unit_start(tf_unit*, void (*)(void*), void*) { return TF_ERR_STATE; }
extern "C" void tf_unit_wait(tf_unit*) {}
extern "C" void tf_unit_destroy(tf_unit*) {}
#endif
