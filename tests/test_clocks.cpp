// SPDX-License-Identifier: GPL-3.0-or-later
// The clock steps the host's governor uses (lsfg_npu_local.c: 0 = MAX, 1 = TURBO, 2 = NOM_PLUS, 3 = NOM), as the build without the
// SDK sends them (dsp/sys/HAP_power.h): each has a number the DSP is given, none is refused, and a later one is never faster.
#include <assert.h>
#include <malloc.h>
#include "tf_power.cpp"

static int sent, calls;
extern "C" {
int tf_sys_power_set(void*, void* request) { sent = ((tf_sys_dcvs_v2*)request)->target_corner; calls++; return 0; }
unsigned long long qurt_sysclock_get_hw_ticks() { return 0; }
}

int main() {
  int client, last = 256;
  for (int corner = 0; corner <= 3; corner++) {
    int64_t rc[5] = {1, 1, 0, 1, 1};
    sent = calls = 0;
    assert(tf_power(&client, 1 | corner << 4, rc) == 0 && !rc[0] && !rc[1] && calls == 1);
    assert(sent > 0 && sent <= last);
    last = sent;
  }
  sent = -1;
  assert(tf_power(&client, 0, nullptr) == 0 && sent == 0);   // the vote handed back
  calls = 0;
  assert(tf_power(&client, 1 | 6 << 4, nullptr) != 0 && !calls);   // SVS: no public number, and the caller is told
}
