// SPDX-License-Identifier: GPL-3.0-or-later
// For tests/test_l4.c: LSFG 4's pipeline on its own, in plain C++, one worker, all the memory it wants: what the calls' results must
// be. And parameters without a DLL. (In a namespace of its own: tests/l4_dsp.cpp has the same classes with the engine's kernels.)
#define l4 l4_plain
#define L4K l4::ref
#include <malloc.h>
#include <stdlib.h>
#include "l4_pipe.h"

extern "C" {
static l4::Pipe* ref_pipe;
static l4::Blob ref_blob;
static uint8_t *ref_v, *ref_d;
void ref_close(void) { delete ref_pipe; free(ref_v); free(ref_d); ref_pipe = nullptr; ref_v = ref_d = nullptr; }
int ref_open(const void* blob, int w, int h) {   // the pyramid's levels, 0: refused
  ref_close();
  memcpy(&ref_blob, blob, sizeof ref_blob);
  ref_pipe = new l4::Pipe();
  if (!ref_pipe->plan(w, h, 1, &ref_blob, (size_t)64 << 20)) return 0;
  ref_v = (uint8_t*)memalign(4096, ref_pipe->vtcm_bytes()); ref_d = (uint8_t*)memalign(4096, ref_pipe->ddr_bytes() + 128);
  ref_pipe->place(ref_v, ref_d);
  return ref_pipe->level_count();
}
int ref_frame(const uint8_t* const* mip, uint8_t* const* out, int reset) {   // 1: with the flows and blends
  l4::Io io = {};
  for (int l = 0; l < ref_pipe->level_count(); l++) io.mip[l] = mip[l];
  for (int k = 0; k < 4; k++) { io.flow[k] = out[k]; io.blend[k] = out[4 + k]; }
  io.moved[0] = out[8]; io.moved[1] = out[9]; io.mask = out[10];
  ref_pipe->begin(io, reset != 0);
  ref_pipe->work(0);
  return ref_pipe->end() ? ref_pipe->generated() : -1;
}

// Parameters without a DLL: random ones that keep the features and flows inside their ranges, so that a picture still shows
int made_up_blob(void* to, uint32_t seed) {
  using namespace l4;
  static Blob b;
  memset(&b, 0, sizeof b);
  uint64_t s = seed * 2654435761ull + 88172645463325252ull;
  auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); };
  auto in = [&](int lo, int hi) { return lo + (int)(rnd() % (uint32_t)(hi - lo + 1)); };
  memcpy(b.magic, "TFL4", 4); b.version = 1; b.bytes = (int32_t)sizeof b;
  for (int k = 0; k < NCONV; k++) {
    ConvParams& c = b.conv[k];
    c.cout = CONV_SHAPE[k].cout; c.R = 6;
    for (int o = 0; o < c.cout; o++) {
      for (int i = 0; i < 36 * 4; i++) ((int8_t*)(c.w + o * 36))[i] = (int8_t)in(-20, 20);
      c.bias[o] = in(0, 40000); c.M[o] = in(1 << 30, 0x7FFFFFFF);
    }
  }
  for (int k = 0; k < NMATCH; k++) {
    MatchParams& m = b.match[k];
    m.r = MATCH_SHAPE[k].r; m.nsearch = MATCH_SHAPE[k].nsearch; m.cout = MATCH_SHAPE[k].cout; m.R = 5;
    for (size_t i = 0; i < sizeof m.w; i++) ((int8_t*)m.w)[i] = (int8_t)in(-15, 15);
    for (int o = 0; o < 16; o++) { m.bias[o] = in(0, 20000); m.M[o] = in(1 << 30, 0x7FFFFFFF); }
  }
  b.k426 = 600; b.sh428 = 8;
  for (int o = 0; o < 8; o++) for (int i = 0; i < 9; i++) b.w428[o][i] = (int16_t)in(-300, 300);
  for (size_t i = 0; i < sizeof b.w420; i++) ((int8_t*)b.w420)[i] = (int8_t)in(-20, 20);
  memcpy(to, &b, sizeof b);
  return (int)sizeof b;
}
void spoil_blob(void* blob, int how) {   // what the engine must refuse
  l4::Blob& b = *(l4::Blob*)blob;
  switch (how) {
    case 0: b.magic[0] = 'X'; break;
    case 1: b.version = 2; break;
    case 2: b.bytes--; break;
    case 3: b.conv[3].R = 0; break;
    case 4: b.conv[l4::NCONV - 1].cout ^= 1; break;
    case 5: b.match[1].nsearch++; break;
    case 6: b.match[0].R = 40; break;
    case 7: b.sh428 = 0; break;
    case 8: for (auto& w : b.w428) for (auto& v : w) v = 32767; break;
    default: b.k426 = -1; break;
  }
}
}
