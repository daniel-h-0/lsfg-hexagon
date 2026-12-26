// SPDX-License-Identifier: GPL-3.0-or-later
// TFE_PIPE_LSFG4 (tf_lsfg4.cpp): LSFG 4's analysis of one game frame, inside the thorflow engine.
#pragma once
#include <stdint.h>
#include "tf_engine_abi.h"

struct tf_lsfg4;
struct tf_engine;

#ifdef __cplusplus
extern "C" {
#endif
// cfg: the engine's TFE_CFG_* (W, H = the flow's size, THREADS, VTCM_BYTES); flags: TFE_FLAG_*; blob: "TFL4", from the host's
// lsfg_npu_l4_build. Holds its VTCM, and the matrix unit with its power, until close. TF_ERR_NOMEM: this flow size does not fit in it; a smaller one may.
// info[5] = whether the matrix unit is used (TFL_UNIT_*), info[8] = VTCM bytes held, info[9] = bytes used, info[10] = bytes in main memory, info[11] = the pyramid's levels, and << 8 the
// workers used (fewer than asked for when more do not fit).
int tf_lsfg4_open(struct tf_lsfg4** out, const int* cfg, int flags, const uint8_t* blob, int nblob, int64_t* info, int ninfo);
// One game frame: offs TFL_OFFS_N, flags TFR_RESET or 0, stats TFF_ST_N (TFL_ST_*).
int tf_lsfg4_run(struct tf_lsfg4* f, struct tf_engine* e, const uint8_t* in, int in_len, uint8_t* out, int out_len,
                 const int* offs, int noffs, int flags, int64_t* st, int nst);
void tf_lsfg4_close(struct tf_lsfg4* f);
#ifdef __cplusplus
}
#endif
