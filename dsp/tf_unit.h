// SPDX-License-Identifier: GPL-3.0-or-later
// The matrix unit's thread: it has no HVX context, and has the unit for the time of one function a call. The unit comes with a VTCM
// lease (tf_vtcm's `unit`), so nobody outside this process can have it meanwhile; between the calls it is not locked.
//
//   tf_unit u = {}; tf_unit_init(&u, lease.ctx);      // after tf_vtcm_acquire
//   if (!tf_unit_start(&u, fn, arg)) { ...; tf_unit_wait(&u); }   // fn runs beside the caller, or not at all
//   tf_unit_destroy(&u);                              // before tf_vtcm_release
//
// The system's lock has no time limit. The caller waits TF_UNIT_WAIT_US for it and then goes on without: the thread gives the unit
// back as soon as it gets it, and no later start succeeds. Only the destroy waits for that thread, for as long as it takes.
// With -DTF_NO_MATRIX_UNIT every call fails.
#pragma once
#include <stdint.h>
#include "qurt.h"

#ifndef TF_UNIT_WAIT_US
#define TF_UNIT_WAIT_US 4000   // (a lock takes about 1 us and waking the thread some 20: only a lock that hangs takes this long)
#endif

typedef struct tf_unit {
  unsigned int ctx;
  int up;                      // the thread is there
  int quit;                    // (this one and the next: atomic)
  int state;                   // the answer to a start (tf_unit.cpp)
  void (*fn)(void* arg);
  void* arg;
  uint64_t lock_ticks;         // the last start: until its answer
  qurt_thread_t tid;
  void* stack;
  qurt_sem_t go, done;
} tf_unit;

#ifdef __cplusplus
extern "C" {
#endif
// Whether the unit is one that l4_hmx.h has been checked on: a V73's.
int tf_unit_known(void);
int tf_unit_init(tf_unit* u, unsigned int ctx);
// 0: the thread has the unit and runs fn(arg). TF_ERR_STATE: the lock was refused; TF_ERR_THREAD: it did not come in time.
int tf_unit_start(tf_unit* u, void (*fn)(void* arg), void* arg);
void tf_unit_wait(tf_unit* u);   // after a start that gave 0: until fn is through and the unit given back
void tf_unit_destroy(tf_unit* u);
#ifdef __cplusplus
}
#endif
