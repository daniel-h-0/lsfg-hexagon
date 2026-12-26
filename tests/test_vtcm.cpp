// SPDX-License-Identifier: GPL-3.0-or-later
// Exercise the DSP's allocation policy with a resource manager that can offer
// more bytes across several pages than it can provide on one page; and the
// matrix unit's order: powered before it is acquired, until it is released.
#include <assert.h>
#include <malloc.h>
#include "tf_power.cpp"

static constexpr unsigned MB = 1u << 20;
static unsigned total, avail, page, requested, calls, releases;
static bool single_page, null_ptr, unit, no_attribute, no_power, no_unit;
static const char* steps = "";   // what has to happen next: P(ower), A(cquire), R(elease), O(ff)
static void step(char c) { if (c == *steps) steps++; else if (unit || c == 'P' || c == 'O') assert(!"in another order"); }
static unsigned char memory;

extern "C" {
unsigned long long qurt_sysclock_get_hw_ticks() { return 0; }
int compute_resource_query_VTCM(unsigned, unsigned* size, void*, unsigned* free_bytes, void*) {
  *size = total;
  *free_bytes = avail;
  return total ? 0 : -1;
}
int tf_sys_power_set(void* client, void* request) {
  const uint32_t* q = (const uint32_t*)request;
  assert(client && q[0] == 13 && !q[1]);
  for (int i = 3; i < 64; i++) assert(!q[i]);
  if (q[2] && no_power) return -1;
  step(q[2] ? 'P' : 'O');
  return 0;
}
int compute_resource_attr_init(compute_res_attr_t*) { unit = false; return 0; }
int compute_resource_attr_set_hmx_param(compute_res_attr_t*, unsigned char on) { unit = on; return no_attribute ? -1 : 0; }
int compute_resource_attr_set_vtcm_param(compute_res_attr_t*, unsigned size, unsigned char single) {
  requested = size;
  single_page = single != 0;
  return 0;
}
unsigned compute_resource_acquire(compute_res_attr_t*, unsigned) {
  calls++;
  assert(single_page);
  if (unit) step('A');
  if (unit && no_unit) return 0;
  return requested <= page ? 42 : 0;
}
void* compute_resource_attr_get_vtcm_ptr(compute_res_attr_t*) { return null_ptr ? nullptr : &memory; }
int compute_resource_release(unsigned ctx) { assert(ctx == 42); if (unit) step('R'); releases++; return 0; }
}

static void check(unsigned capacity, unsigned available, unsigned largest, unsigned cap,
                  unsigned expected, unsigned attempts) {
  total = capacity * MB;
  avail = available * MB;
  page = largest * MB;
  calls = releases = 0;
  tf_vtcm v = {};
  const int rc = tf_frame_vtcm_acquire(&v, cap * MB);
  assert(rc == (expected ? 0 : TF_ERR_VTCM));
  assert(calls == attempts && v.size == expected * MB);
  assert(v.ctx == (expected ? 42u : 0u) && v.ptr == (expected ? &memory : nullptr));
  assert(tf_vtcm_release(&v) == 0);
  assert(releases == (null_ptr ? attempts : (expected ? 1u : 0u)));
  assert(!v.ctx && !v.ptr && !v.size);
}

// The matrix unit is wanted with 8 MB: whether it comes, and the steps to it and back
static void with_unit(unsigned available, bool expected, unsigned attempts, const char* order) {
  total = page = 8 * MB; avail = available * MB; calls = releases = 0; steps = order;
  tf_vtcm v = {};
  v.unit = 1;
  assert(tf_frame_vtcm_acquire(&v, 0) == 0 && v.unit == expected && v.size == available * MB && calls == attempts);
  tf_vtcm same = v;
  assert(tf_frame_vtcm_acquire(&v, 0) == TF_ERR_STATE && v.unit == same.unit && v.ctx == same.ctx);
  assert(tf_vtcm_release(&v) == 0 && releases == 1 && !v.unit && !*steps);
}

int main() {
  check(8, 8, 8, 0, 8, 1);
  check(4, 4, 4, 0, 4, 1);
  check(8, 8, 8, 4, 4, 1);
  check(8, 4, 4, 0, 4, 1);
  check(8, 8, 4, 0, 4, 2);
  check(0, 0, 4, 0, 4, 2);   // query unavailable
  check(4, 4, 1, 0, 0, 1);   // four 1 MB pages cannot hold our gather regions
  check(8, 8, 1, 0, 0, 2);
  check(2, 2, 2, 0, 0, 0);
  check(8, 8, 8, 3, 0, 0);
  null_ptr = true;
  check(8, 8, 8, 0, 0, 2);   // a failed mapping releases each acquired context
  null_ptr = false;
  with_unit(8, true, 1, "PARO");
  with_unit(4, false, 1, "");   // someone else is at work: not asked for
  no_unit = true; with_unit(8, false, 2, "PAO"); no_unit = false;
  no_attribute = true; with_unit(8, false, 1, ""); no_attribute = false;
  no_power = true; with_unit(8, false, 1, "");
}
