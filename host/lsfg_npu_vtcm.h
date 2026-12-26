// SPDX-License-Identifier: GPL-3.0-or-later

// Whether a flow size fits in the DSP's fast memory (VTCM), told before anything is opened. Arithmetic only: no DSP, no DLL, no
// allocation, any thread, at any time, microseconds. The layouts are the DSP library's (dsp/tf_flow.cpp, dsp/kernels/l4_pipe.h); this is
// the same sum, and tests/test_flow_vtcm.cpp compares the two over all kinds of sizes. Change them together.
//
// lsfg_npu_local_flow_fits (lsfg_npu_local.h) asks these for the DSP that the probe found.
//
// A size that fits can still be refused at the open (LSFG_NPU_READY_FLOW_MEMORY): another app may hold a part of the VTCM at that
// moment, or the DSP may be out of ordinary memory.
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// The vector workers the engine runs a w x h flow with, at most `workers` (1 to 8), on a DSP with vtcm_bytes of VTCM in total: fewer
// than asked for when each one's share of the memory leaves no room for more. 0: the size does not fit, or is not one the service
// takes. model: LSFG_NPU_MODEL_3 or LSFG_NPU_MODEL_4 (lsfg_npu.h).
int lsfg_npu_vtcm_workers(uint32_t model, uint32_t w, uint32_t h, int workers, int64_t vtcm_bytes);

// The largest flow of w x h's shape, no larger than that, at which all of the `workers` have room: 1 with *ow and *oh, or 0 (and 0 x 0)
// when there is none. With 1 worker: the largest that fits at all, which may be several times slower than one a little smaller.
int lsfg_npu_vtcm_largest(uint32_t model, uint32_t w, uint32_t h, int workers, int64_t vtcm_bytes, uint32_t *ow, uint32_t *oh);

#ifdef __cplusplus
}
#endif
