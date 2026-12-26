// SPDX-License-Identifier: GPL-3.0-or-later
// host/lsfg_npu_vtcm.c says whether a flow size fits before anything is opened. Here its answer is compared with the DSP library's own
// layouts: LSFG 4's Pipe::plan, and LSFG 3.1's part of frame_open (flow_consts.inc, flow_layout.inc and flow_sizes.inc: cut out of tf_flow.cpp
// and the kernels by run.sh), for every number of workers, with 8 MB and with 4 MB.
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#define L4K l4::ref
#include "l4_pipe.h"
#include "tf_common.h"
#include "tf_pool.h"
#include "pass0_hvx.h"
#include "delta5_hvx.h"
#include "motion_hvx.h"
#include "alpha_hvx.h"
#include "beta_hvx.h"
#include "chain_mask.h"
#include "lsfg_npu.h"
#include "lsfg_npu_vtcm.h"

extern "C" int made_up_blob(void* to, uint32_t seed);   // l4_ref.cpp

namespace fc {
struct ChainPlan { struct { int kind; } hd; struct { uint32_t region; } L; };   // (what a mask's size is made from)
#include "flow_sizes.inc"
}  // namespace fc
using fc::beta_vtcm_bytes;
namespace {
#include "flow_consts.inc"
enum { CH_G = 0 };
// what the layout reads and writes of the engine
struct Level { int w, h, wm, hm; fc::ChainPlan* plan[3]; uint32_t v_prev, v_cur, v_ap, v_gm, v_do1, v_end; };
struct Lease { void* ptr; uint32_t size; };
struct Flow {
  int W, H, threads; Level lv[NL]; AlphaLevel al[NL]; uint8_t* vt; Lease fv; uint32_t vtcm_cap;
  uint32_t l0_slot[3], hi_slot[2][NL], v_work, v_gather, work_bytes, gen_vtcm_off, gen_vtcm_bytes, v_bvt, bvt_stride, vtcm_need;
  int vtcm_4m, vtcm_co0_ovl, l0v_n1; uint8_t vtcm_valid;
  uint8_t *work_ddr[TF_POOL_MAX], *l0_ddr[3], *hi_ddr[2][NL];
};
uint32_t vtcm_there; uint8_t some[128];
void* room(size_t) { return some; }
int lease(Lease* v, uint32_t) { v->ptr = some; v->size = vtcm_there; return 0; }
#define tf_alloc room
#define tf_frame_vtcm_acquire lease
int layout(Flow* f) {
#include "flow_layout.inc"
  return 0;
}
#undef tf_alloc
#undef tf_frame_vtcm_acquire

fc::ChainPlan plans[NL];
int workers_31(int W, int H, int most, uint32_t vtcm) {
  static Flow f; memset(&f, 0, sizeof f);
  f.W = W; f.H = H; vtcm_there = vtcm;
  for (int L = 0; L < NL; L++) {     // (as lsfg_npu_params_pack.c writes the sizes, and parse_blob and frame_open take them)
    alpha_level_sizes(f.al[L], H >> L, W >> L);
    Level& lv = f.lv[L]; lv.w = f.al[L].w2; lv.h = f.al[L].h2;
    lv.wm = f.lv[0].w >> (L < 5 ? L : 5); lv.hm = f.lv[0].h >> (L < 5 ? L : 5);
    plans[L].hd.kind = 0; plans[L].L.region = fc::mask_region(fc::mask_stride(lv.wm), lv.hm); lv.plan[CH_G] = &plans[L];
  }
  for (f.threads = most; f.threads > 0; f.threads--) { const int rc = layout(&f); if (!rc) return f.threads; if (rc != TF_ERR_NOMEM) return -1; }
  return 0;
}
l4::Blob blob;
int workers_4(int W, int H, int most, uint32_t vtcm) {
  static l4::Pipe pipe;
  for (int T = most; T > 0; T--) if (pipe.plan(W, H, T, &blob, vtcm)) return T;
  return 0;
}

int bad, checked, seen[2][2][9];
void check(int model, int W, int H, int most, int mb) {
  const int is = model ? workers_4(W, H, most, (uint32_t)mb << 20) : workers_31(W, H, most, (uint32_t)mb << 20),
            said = lsfg_npu_vtcm_workers(model ? LSFG_NPU_MODEL_4 : LSFG_NPU_MODEL_3, (uint32_t)W, (uint32_t)H, most, (int64_t)mb << 20);
  checked++; seen[model][mb == 8][is < 0 ? 0 : is]++;
  if (is != said && bad++ < 20) printf("LSFG %s %dx%d, %d workers, %d MB: the engine runs %d, foretold %d\n", model ? "4" : "3.1", W, H, most, mb, is, said);
}
uint32_t rnd() { static uint32_t s = 1; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
}  // namespace

int main() {
  if (made_up_blob(&blob, 1) != (int)sizeof blob) return 1;
  const int mbs[2] = {4, 8};
  for (int model = 0; model < 2; model++) for (const int mb : mbs) {
    const int least = model ? 64 : 256;
    // anywhere
    for (int k = 0; k < (model ? 1500 : 60000); k++) check(model, least + (int)(rnd() % (uint32_t)(4097 - least)), least + (int)(rnd() % (uint32_t)(4097 - least)), 1 + (int)(rnd() % 8), mb);
    // and on both sides of the edge, in many shapes: there one byte more or less shows
    for (int k = 0; k < (model ? 300 : 6000); k++) {
      const uint32_t m = model ? LSFG_NPU_MODEL_4 : LSFG_NPU_MODEL_3, w = 512 + rnd() % 3585, h = 512 + rnd() % 3585; const int most = 1 + (int)(rnd() % 8);
      uint32_t ow = 0, oh = 0;
      if (!lsfg_npu_vtcm_largest(m, w, h, most, (int64_t)mb << 20, &ow, &oh)) { if (lsfg_npu_vtcm_workers(m, w, h, most, (int64_t)mb << 20) == most) { bad++; printf("%ux%u fits, but no size of its shape\n", w, h); } continue; }
      if (lsfg_npu_vtcm_workers(m, ow, oh, most, (int64_t)mb << 20) != most) { bad++; printf("%ux%u has no room for %d workers\n", ow, oh, most); }
      if (ow > w || oh > h || oh != (uint32_t)((uint64_t)h * ow / w)) { bad++; printf("%ux%u is not %ux%u's shape\n", ow, oh, w, h); }
      check(model, (int)ow, (int)oh, most, mb);
      if (ow < w) {
        for (uint32_t x = ow + 1; x <= w && (x < ow + 200 || k < 200); x++)   // (nothing above it either, rounded sizes or not)
          if (lsfg_npu_vtcm_workers(m, x, (uint32_t)((uint64_t)h * x / w), most, (int64_t)mb << 20) == most) { bad++; printf("%ux%u is not the largest of %ux%u with %d workers, %d MB: %u is\n", ow, oh, w, h, most, mb, x); break; }
        for (uint32_t d = 1; d < 4; d++) check(model, (int)(ow + d), (int)((uint64_t)h * (ow + d) / w), most, mb);
      }
    }
  }
  // what is not a size, a model or a DSP of the engine's
  uint32_t ow = 1, oh = 1;
  const int64_t large = 8 << 20;
  if (lsfg_npu_vtcm_workers(LSFG_NPU_MODEL_3, 255, 1080, 6, large) || lsfg_npu_vtcm_workers(LSFG_NPU_MODEL_4, 1280, 63, 6, large) || lsfg_npu_vtcm_workers(LSFG_NPU_MODEL_3, 4097, 256, 6, large)
      || lsfg_npu_vtcm_workers(7, 1280, 720, 6, large) || lsfg_npu_vtcm_workers(LSFG_NPU_MODEL_3, 1280, 720, 0, large) || lsfg_npu_vtcm_workers(LSFG_NPU_MODEL_3, 1280, 720, -1, large)
      || lsfg_npu_vtcm_workers(LSFG_NPU_MODEL_3, 640, 360, 6, (4 << 20) - 1) || lsfg_npu_vtcm_workers(LSFG_NPU_MODEL_4, 640, 360, 6, -1)
      || lsfg_npu_vtcm_largest(LSFG_NPU_MODEL_3, 0, 0, 6, large, &ow, &oh) || ow || oh || lsfg_npu_vtcm_largest(LSFG_NPU_MODEL_3, 1280, 200, 6, large, &ow, &oh)) { bad++; printf("a size, model or DSP that is none fits\n"); }
  // more than 8 MB or 8 workers is no more than the engine takes; and a wide flow whose half is too low still has a largest size
  if (lsfg_npu_vtcm_workers(LSFG_NPU_MODEL_3, 1920, 1080, 99, (int64_t)1 << 40) != lsfg_npu_vtcm_workers(LSFG_NPU_MODEL_3, 1920, 1080, 8, large)) { bad++; printf("a larger DSP is not taken for one of 8 MB\n"); }
  if (!lsfg_npu_vtcm_largest(LSFG_NPU_MODEL_3, 4096, 700, 6, 4 << 20, &ow, &oh) || oh < 256) { bad++; printf("no size of a wide shape\n"); }
  for (int model = 0; model < 2; model++) for (int k = 0; k < 2; k++) {
    printf("LSFG %s, %d MB, sizes by the workers they run with:", model ? "4" : "3.1", mbs[k]);
    for (int T = 0; T < 9; T++) printf(" %d", seen[model][k][T]);
    printf("\n");
  }
  printf("%d sizes checked, %d wrong\n", checked, bad);
  return bad != 0;
}
