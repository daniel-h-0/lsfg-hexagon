// SPDX-License-Identifier: GPL-3.0-or-later
// The Tier 2 kernels' host twins (built without __hexagon__, so no HVX code runs here) against references:
//   - dsp/kernels/mip_rgba_hvx.h vs exact float 255_mipmaps reference
//   - dsp/kernels/gen_hvx.h vs exact float 256_generate reference, its moving windows, the rotated output and the HUD hold
//   - dsp/kernels/bacteria_hvx_v2.h, and rot_rgba_hvx.h's rotation
//   - VTCM Page 0 / Page 1 budget calculation at 720p, 1080p, 1440p for 4, 6, 8 workers
#include "mip_rgba_hvx.h"
#include "gen_hvx.h"
#include "bacteria_hvx_v2.h"
#include "chain_mask.h"
#include "beta_hvx.h"
#include "delta5_hvx.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                                           \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL line %d: %s -- ", __LINE__, #cond);               \
      std::fprintf(stderr, __VA_ARGS__);                                           \
      std::fprintf(stderr, "\n");                                                  \
      g_fail++;                                                                    \
    }                                                                              \
  } while (0)

// Deterministic PRNG for reproducible synthetic images & motion fields
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
  uint32_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (uint32_t)(z ^ (z >> 31));
  }
  float uniform(float lo, float hi) {
    return lo + (hi - lo) * ((float)(next() >> 8) / 16777216.0f);
  }
};

// Fill synthetic RGBA8 image with gradients, edges, checkerboard patches, and noise.
std::vector<uint8_t> make_rgba_image(int w, int h, int stride, uint64_t seed, int phase) {
  std::vector<uint8_t> buf((size_t)h * (size_t)stride + 64u, 0xA5);
  Rng rng(seed);
  for (int y = 0; y < h; y++) {
    uint8_t* row = buf.data() + (size_t)y * (size_t)stride;
    for (int x = 0; x < w; x++) {
      uint8_t r, g, b, a;
      if (y < 8 && x < 8) {
        r = g = b = 0; a = 255;
      } else if (y < 8 && x >= w - 8) {
        r = g = b = 255; a = 255;
      } else if (((x >> 4) + (y >> 4) + phase) % 7 == 0) {
        // High-contrast checkerboard
        const int v = ((x + y + phase) & 1) ? 245 : 10;
        r = (uint8_t)v; g = (uint8_t)(255 - v); b = (uint8_t)((v * 3) & 255); a = 200;
      } else {
        const float fx = (float)x / (float)(w > 1 ? w - 1 : 1);
        const float fy = (float)y / (float)(h > 1 ? h - 1 : 1);
        const int n = (int)(rng.next() & 31u) - 16;
        r = (uint8_t)std::clamp((int)std::lround(255.0f * (0.5f + 0.4f * std::sin(fx * 9.0f + phase * 0.7f))) + n, 0, 255);
        g = (uint8_t)std::clamp((int)std::lround(255.0f * (0.5f + 0.4f * std::cos(fy * 7.0f - phase * 0.5f))) + n, 0, 255);
        b = (uint8_t)std::clamp((int)std::lround(255.0f * (0.25f + 0.5f * fx * fy)) + n, 0, 255);
        a = (uint8_t)((x * 3 + y * 5 + phase * 17) & 255);
      }
      row[4 * x + 0] = r;
      row[4 * x + 1] = g;
      row[4 * x + 2] = b;
      row[4 * x + 3] = a;
    }
  }
  return buf;
}

// ---------------- Reference 255_mipmaps (exact double/float shader model) ----------------
void ref_mipmaps(const uint8_t* src, int stride, int img_w, int img_h,
                 int flow_w, int flow_h, float ris,
                 std::vector<uint8_t> out[7]) {
  std::vector<double> cur((size_t)flow_w * (size_t)flow_h);
  auto sample_rgba = [&](double sx, double sy, double rgba[4]) {
    const int ix0 = (int)std::floor(sx);
    const int iy0 = (int)std::floor(sy);
    const double fx = sx - ix0;
    const double fy = sy - iy0;
    auto fetch = [&](int ix, int iy, int ch) -> double {
      if (ix < 0 || ix >= img_w || iy < 0 || iy >= img_h) return 0.0;
      return (double)src[(size_t)iy * (size_t)stride + (size_t)ix * 4u + (size_t)ch];
    };
    for (int ch = 0; ch < 4; ch++) {
      const double c00 = fetch(ix0, iy0, ch);
      const double c10 = fetch(ix0 + 1, iy0, ch);
      const double c01 = fetch(ix0, iy0 + 1, ch);
      const double c11 = fetch(ix0 + 1, iy0 + 1, ch);
      const double v0 = c00 * (1.0 - fx) + c10 * fx;
      const double v1 = c01 * (1.0 - fx) + c11 * fx;
      rgba[ch] = v0 * (1.0 - fy) + v1 * fy;
    }
  };

  out[0].resize((size_t)flow_w * (size_t)flow_h);
  for (int y = 0; y < flow_h; y++) {
    const double sy = ((double)y + 0.5) * (double)ris - 0.5;
    for (int x = 0; x < flow_w; x++) {
      const double sx = ((double)x + 0.5) * (double)ris - 0.5;
      double c[4];
      sample_rgba(sx, sy, c);
      const double luma = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
      cur[(size_t)y * (size_t)flow_w + (size_t)x] = luma;
      out[0][(size_t)y * (size_t)flow_w + (size_t)x] = (uint8_t)std::clamp((int)std::lround(luma), 0, 255);
    }
  }
  int w = flow_w, h = flow_h;
  for (int L = 1; L < 7; L++) {
    const int nw = w >> 1, nh = h >> 1;
    std::vector<double> nxt((size_t)nw * (size_t)nh);
    out[L].resize((size_t)nw * (size_t)nh);
    for (int y = 0; y < nh; y++) {
      for (int x = 0; x < nw; x++) {
        const double v = 0.25 * (cur[(size_t)(2 * y) * w + (2 * x)] +
                                 cur[(size_t)(2 * y) * w + (2 * x + 1)] +
                                 cur[(size_t)(2 * y + 1) * w + (2 * x)] +
                                 cur[(size_t)(2 * y + 1) * w + (2 * x + 1)]);
        nxt[(size_t)y * nw + x] = v;
        out[L][(size_t)y * nw + x] = (uint8_t)std::clamp((int)std::lround(v), 0, 255);
      }
    }
    cur.swap(nxt);
    w = nw; h = nh;
  }
}

void test_mip_case(const char* name, int img_w, int img_h, int stride_pad,
                   int flow_w, int flow_h, float ris, int threads) {
  const int stride = img_w * 4 + stride_pad;
  auto img = make_rgba_image(img_w, img_h, stride, 0x12345678ull ^ (uint64_t)(img_w * 31 + flow_w), 0);

  std::vector<uint8_t> ref[7];
  ref_mipmaps(img.data(), stride, img_w, img_h, flow_w, flow_h, ris, ref);

  // Allocate mip buffers with 64-byte guard canaries on each end
  const uint8_t CANARY = 0x5A;
  std::vector<uint8_t> mip_storage[7];
  uint8_t* mip_ptrs[7];
  for (int L = 0; L < 7; L++) {
    const size_t n = (size_t)(flow_w >> L) * (size_t)(flow_h >> L);
    mip_storage[L].assign(n + 128u, CANARY);
    mip_ptrs[L] = mip_storage[L].data() + 64u;
  }

  const int fast_1to1 = (flow_w == img_w && flow_h == img_h && std::fabs(ris - 1.0f) < 1e-5f) ? 1 : 0;
  const size_t scr_need = tf_mip::mip_rgba_scratch_bytes(img_w, flow_w, fast_1to1, threads);
  std::vector<uint8_t> scratch(scr_need + 256u, 0);

  tf_mip::MipRgbaPlan plan;
  const bool ok = tf_mip::mip_rgba_plan_init(plan, img.data(), stride, img_w, img_h, flow_w, flow_h, ris,
                                             mip_ptrs, scratch.data(), scratch.size(), threads);
  CHECK(ok, "%s: mip_rgba_plan_init failed", name);
  if (!ok) return;
  CHECK(plan.fast_1to1 == fast_1to1, "%s: fast_1to1 mismatch", name);

  // Execute stripes across `threads` real host threads
  std::vector<std::thread> pool;
  for (int w = 0; w < threads; w++) {
    pool.emplace_back([&, w]() {
      for (int s = w; s < plan.n_stripes; s += threads)
        tf_mip::mip_rgba_stripe(plan, s, w);
    });
  }
  for (auto& th : pool) th.join();

  // Verify accuracy & canary integrity across all 7 levels
  int worst_max_diff = 0;
  double worst_mae = 0.0;
  for (int L = 0; L < 7; L++) {
    const size_t n = (size_t)(flow_w >> L) * (size_t)(flow_h >> L);
    int canary_bad = 0;
    for (size_t i = 0; i < 64u; i++) {
      if (mip_storage[L][i] != CANARY || mip_storage[L][64u + n + i] != CANARY) canary_bad++;
    }
    CHECK(canary_bad == 0, "%s L%d: canary corrupted (%d bytes)", name, L, canary_bad);

    int max_diff = 0;
    uint64_t sum_diff = 0;
    for (size_t i = 0; i < n; i++) {
      const int d = std::abs((int)mip_ptrs[L][i] - (int)ref[L][i]);
      if (d > max_diff) max_diff = d;
      sum_diff += (uint64_t)d;
    }
    const double mae = n ? (double)sum_diff / (double)n : 0.0;
    if (max_diff > worst_max_diff) worst_max_diff = max_diff;
    if (mae > worst_mae) worst_mae = mae;
    CHECK(max_diff <= 1, "%s L%d (%dx%d): max_diff=%d > 1 (mae=%.4f)",
          name, L, flow_w >> L, flow_h >> L, max_diff, mae);
  }
  std::printf("  mip %-28s [%dx%d -> %dx%d ris=%.4f T=%d fast=%d]: max_diff=%d mae=%.4f\n",
              name, img_w, img_h, flow_w, flow_h, ris, threads, fast_1to1, worst_max_diff, worst_mae);
}

// ---------------- Reference 256_generate (exact double/float shader model) ----------------
static inline int plane_stride_u16_ref(int w) { return 128 + ((2 * w + 255) & ~255) + 128; }

void ref_generate(const uint8_t* prev, int prev_stride,
                  const uint8_t* cur, int cur_stride,
                  const uint8_t* outg, const uint8_t* outda, const uint8_t* outdb,
                  int ow, int oh, int ps16,
                  int img_w, int img_h, float t, float ris,
                  std::vector<uint8_t>& out_ref) {
  out_ref.resize((size_t)img_w * (size_t)img_h * 4u);
  const int row_b = 4 * ps16;

  auto sample_planar_edge = [&](const uint8_t* pl, double gx, double gy, double inv_scale, double out4[4]) {
    if (gx < 0.0) gx = 0.0;
    if (gx > (double)(ow - 1)) gx = (double)(ow - 1);
    if (gy < 0.0) gy = 0.0;
    if (gy > (double)(oh - 1)) gy = (double)(oh - 1);
    const int x0 = std::clamp((int)std::floor(gx), 0, ow - 1);
    const int y0 = std::clamp((int)std::floor(gy), 0, oh - 1);
    const int x1 = std::min(x0 + 1, ow - 1);
    const int y1 = std::min(y0 + 1, oh - 1);
    const double fx = gx - x0, fy = gy - y0;
    for (int ch = 0; ch < 4; ch++) {
      auto rd = [&](int x, int y) -> double {
        const uint16_t* r = (const uint16_t*)(pl + (size_t)y * (size_t)row_b + (size_t)ch * (size_t)ps16);
        return ((double)((int)r[x] - 32768)) * inv_scale;
      };
      const double v0 = rd(x0, y0) * (1.0 - fx) + rd(x1, y0) * fx;
      const double v1 = rd(x0, y1) * (1.0 - fx) + rd(x1, y1) * fx;
      out4[ch] = v0 * (1.0 - fy) + v1 * fy;
    }
  };

  auto sample_rgba_border = [&](const uint8_t* img, int stride, double sx, double sy, double out4[4]) {
    const int x0 = (int)std::floor(sx);
    const int y0 = (int)std::floor(sy);
    const double fx = sx - x0, fy = sy - y0;
    auto rd = [&](int x, int y, int ch) -> double {
      if (x < 0 || x >= img_w || y < 0 || y >= img_h) return 0.0;
      return (double)img[(size_t)y * (size_t)stride + (size_t)x * 4u + (size_t)ch];
    };
    for (int ch = 0; ch < 4; ch++) {
      const double v0 = rd(x0, y0, ch) * (1.0 - fx) + rd(x0 + 1, y0, ch) * fx;
      const double v1 = rd(x0, y0 + 1, ch) * (1.0 - fx) + rd(x0 + 1, y0 + 1, ch) * fx;
      out4[ch] = v0 * (1.0 - fy) + v1 * fy;
    }
  };

  auto sample_logit_border = [&](int ch, double lx, double ly) -> double {
    const int x0 = (int)std::floor(lx);
    const int y0 = (int)std::floor(ly);
    const double fx = lx - x0, fy = ly - y0;
    auto rd = [&](int x, int y) -> double {
      if (x < 0 || x >= ow || y < 0 || y >= oh) return 0.0;
      const uint16_t* r = (const uint16_t*)(outdb + (size_t)y * (size_t)row_b + (size_t)ch * (size_t)ps16);
      return ((double)((int)r[x] - 32768)) / 1024.0;
    };
    const double v0 = rd(x0, y0) * (1.0 - fx) + rd(x0 + 1, y0) * fx;
    const double v1 = rd(x0, y0 + 1) * (1.0 - fx) + rd(x0 + 1, y0 + 1) * fx;
    return v0 * (1.0 - fy) + v1 * fy;
  };

  const double td = (double)t;
  const double omt = 1.0 - td;
  const double ka = 2.0 * (double)ris * td;
  const double kb = 2.0 * (double)ris * omt;

  for (int y = 0; y < img_h; y++) {
    const double v0 = ((double)y + 0.5) / (double)img_h;
    const double gy = v0 * (double)oh - 0.5;
    for (int x = 0; x < img_w; x++) {
      const double u0 = ((double)x + 0.5) / (double)img_w;
      const double gx = u0 * (double)ow - 0.5;
      double g[4], d[4];
      sample_planar_edge(outg, gx, gy, 1.0 / 256.0, g);
      sample_planar_edge(outda, gx, gy, 1.0 / 256.0, d);

      const double sx[4] = {x + g[0] * ka, x + g[2] * kb, x + d[0] * ka, x + d[2] * kb};
      const double sy[4] = {y + g[1] * ka, y + g[3] * kb, y + d[1] * ka, y + d[3] * kb};

      double c[4][4];
      sample_rgba_border(prev, prev_stride, sx[0], sy[0], c[0]);
      sample_rgba_border(cur,  cur_stride,  sx[1], sy[1], c[1]);
      sample_rgba_border(prev, prev_stride, sx[2], sy[2], c[2]);
      sample_rgba_border(cur,  cur_stride,  sx[3], sy[3], c[3]);

      double l[4];
      for (int k = 0; k < 4; k++) {
        const double uk = (sx[k] + 0.5) / (double)img_w;
        const double vk = (sy[k] + 0.5) / (double)img_h;
        l[k] = sample_logit_border(k, uk * (double)ow - 0.5, vk * (double)oh - 0.5);
      }
      const double ml = std::max(std::max(l[0], l[1]), std::max(l[2], l[3]));
      double w[4];
      for (int k = 0; k < 4; k++) w[k] = std::exp(l[k] - ml);
      const double wsum = w[0] + w[1] + w[2] + w[3];
      const double wt[4] = {omt * w[0], td * w[1], omt * w[2], td * w[3]};
      const double denom = wt[0] + wt[1] + wt[2] + wt[3] + 1e-8 * wsum;

      uint8_t* dst = out_ref.data() + ((size_t)y * (size_t)img_w + (size_t)x) * 4u;
      for (int ch = 0; ch < 4; ch++) {
        const double num = wt[0] * c[0][ch] + wt[1] * c[1][ch] + wt[2] * c[2][ch] + wt[3] * c[3][ch];
        const double val = num / denom;
        dst[ch] = (uint8_t)std::clamp((int)std::lround(val), 0, 255);
      }
    }
  }
}

struct FlowFields {
  int ow, oh, ps16;
  std::vector<uint8_t> outg, outda, outdb;
  const uint8_t* g_ptr() const { return outg.data() + 128; }
  const uint8_t* da_ptr() const { return outda.data() + 128; }
  const uint8_t* db_ptr() const { return outdb.data() + 128; }
};

enum MotionPattern {
  PAT_SMOOTH_AND_BORDER = 0,
  PAT_EXTREME_MOTION = 1,
  PAT_EXTREME_LOGITS = 2,
  PAT_PAN = 3,         // a coherent vertical pan: the two images' samples leave the centred window in opposite directions
  PAT_PAN_TURN = 4,    // the same pan downward in the top third, still in the middle, upward in the bottom third
  PAT_PAN_HUD = 5,     // the pan, but the left eighth still (a HUD): wider than a ring, mostly in one place
};

FlowFields make_flow_fields(int ow, int oh, MotionPattern pat, uint64_t seed) {
  FlowFields ff;
  ff.ow = ow; ff.oh = oh; ff.ps16 = plane_stride_u16_ref(ow);
  const size_t bytes = (size_t)oh * 4u * (size_t)ff.ps16 + 512u;
  ff.outg.assign(bytes, 0);
  ff.outda.assign(bytes, 0);
  ff.outdb.assign(bytes, 0);
  Rng rng(seed);
  const int row_b = 4 * ff.ps16;

  auto put = [&](std::vector<uint8_t>& buf, int x, int y, int ch, double val, double scale) {
    int code = (int)std::lround(val * scale) + 32768;
    code = std::clamp(code, 0, 65535);
    uint16_t* r = (uint16_t*)(buf.data() + 128 + (size_t)y * (size_t)row_b + (size_t)ch * (size_t)ff.ps16);
    r[x] = (uint16_t)code;
  };

  for (int y = 0; y < oh; y++) {
    for (int x = 0; x < ow; x++) {
      const double fx = (double)x / (double)(ow > 1 ? ow - 1 : 1);
      const double fy = (double)y / (double)(oh > 1 ? oh - 1 : 1);
      double g[4], d[4], l[4];
      if (pat == PAT_SMOOTH_AND_BORDER) {
        // Smooth motion up to +-24 px, with strong outward vectors near edges to hit CLAMP_TO_BORDER
        g[0] = 18.0 * std::sin(fx * 6.0 + fy * 3.0) + (x < 6 ? -20.0 : (x > ow - 7 ? 20.0 : 0.0));
        g[1] = 16.0 * std::cos(fy * 5.0 - fx * 2.0) + (y < 6 ? -20.0 : (y > oh - 7 ? 20.0 : 0.0));
        g[2] = -g[0] * 0.9 + 2.0;
        g[3] = -g[1] * 0.9 - 1.5;
        d[0] = g[0] * 0.8 + 4.0 * std::sin(fy * 9.0);
        d[1] = g[1] * 0.8 - 4.0 * std::cos(fx * 9.0);
        d[2] = -d[0] + 1.0;
        d[3] = -d[1] - 1.0;
        l[0] = 2.0 * std::sin(fx * 5.0);
        l[1] = 2.0 * std::cos(fy * 5.0);
        l[2] = -1.5 * std::sin((fx + fy) * 4.0);
        l[3] = 1.5 * std::cos((fx - fy) * 4.0);
      } else if (pat == PAT_EXTREME_MOTION) {
        // Extreme +-120 px motion (well beyond halo=48) to exercise out-of-strip DDR fallback!
        g[0] = (y & 1) ? 115.0 : -118.0;
        g[1] = (x & 2) ? 122.0 : -124.0;
        g[2] = -g[0] * 0.85;
        g[3] = -g[1] * 0.95;
        d[0] = 95.0 * std::sin(fx * 4.0);
        d[1] = 125.0 * std::cos(fy * 3.0);
        d[2] = -110.0 * std::cos(fx * 5.0);
        d[3] = -120.0 * std::sin(fy * 4.0);
        l[0] = rng.uniform(-3.0f, 3.0f);
        l[1] = rng.uniform(-3.0f, 3.0f);
        l[2] = rng.uniform(-3.0f, 3.0f);
        l[3] = rng.uniform(-3.0f, 3.0f);
      } else if (pat == PAT_PAN || pat == PAT_PAN_TURN || pat == PAT_PAN_HUD) {
        // +-60 px of vertical motion with a few px of texture: at t = 1/3 and ris 1.25 the previous image's samples
        // land 50 rows away, the current image's 100 the other way; each image's alone fits a 128-row ring
        double v = 60.0;
        if (pat == PAT_PAN_TURN) v = fy < 1.0 / 3.0 ? 60.0 : (fy < 2.0 / 3.0 ? 0.0 : -60.0);
        if (pat == PAT_PAN_HUD && fx < 0.125) v = 0.0;
        g[0] = 12.0 * std::sin(fx * 5.0 + fy * 2.0);
        g[1] = -v + 3.0 * std::sin(fx * 7.0);
        g[2] = -g[0] * 0.9;
        g[3] = v + 3.0 * std::cos(fx * 6.0 + fy * 4.0);
        d[0] = g[0] * 0.8 + 3.0 * std::cos(fy * 9.0);
        d[1] = g[1] + 2.0 * std::cos(fx * 9.0);
        d[2] = -d[0];
        d[3] = g[3] - 2.0 * std::sin(fx * 8.0);
        l[0] = 2.0 * std::sin(fx * 5.0);
        l[1] = 2.0 * std::cos(fy * 5.0);
        l[2] = rng.uniform(-2.0f, 2.0f);
        l[3] = 1.5 * std::cos((fx - fy) * 4.0);
      } else {
        // Extreme logits (-12..+12) + moderate motion
        g[0] = 10.0 * std::sin(fx * 4.0);
        g[1] = 10.0 * std::cos(fy * 4.0);
        g[2] = -10.0 * std::sin(fx * 4.0);
        g[3] = -10.0 * std::cos(fy * 4.0);
        d[0] = 6.0; d[1] = -8.0; d[2] = -6.0; d[3] = 8.0;
        const int mode = (x + y) & 3;
        l[0] = (mode == 0) ? 10.0 : -10.0;
        l[1] = (mode == 1) ? 10.0 : (mode == 2 ? 9.8 : -10.0);
        l[2] = (mode == 2) ? 9.8 : -9.5;
        l[3] = (mode == 3) ? 10.0 : -10.0;
      }
      for (int ch = 0; ch < 4; ch++) {
        put(ff.outg, x, y, ch, g[ch], 256.0);
        put(ff.outda, x, y, ch, d[ch], 256.0);
        put(ff.outdb, x, y, ch, l[ch], 1024.0);
      }
    }
  }
  return ff;
}

// the generate stage on its own scheduler, one thread per worker
void run_gen(tf_gen::GenCtx* c, int threads) {
  std::vector<std::thread> pool;
  for (int w = 0; w < threads; w++) pool.emplace_back([c, w]() { tf_gen::gen_worker_loop(c, w); });
  for (auto& th : pool) th.join();
}

void test_gen_case(const char* name, int img_w, int img_h, int stride_pad,
                   int ow, int oh, float t, float ris, MotionPattern pat,
                   int threads, size_t vtcm_bytes) {
  const int prev_stride = img_w * 4 + stride_pad;
  const int cur_stride = img_w * 4 + stride_pad + 32;
  const int out_stride = img_w * 4 + stride_pad + 16;

  auto prev = make_rgba_image(img_w, img_h, prev_stride, 0xA1B2C3D4ull ^ (uint64_t)img_w, 0);
  auto cur  = make_rgba_image(img_w, img_h, cur_stride,  0x55667788ull ^ (uint64_t)img_h, 1);
  auto ff   = make_flow_fields(ow, oh, pat, 0xDEADBEEFull ^ (uint64_t)(ow * 17 + (int)pat));

  std::vector<uint8_t> ref;
  ref_generate(prev.data(), prev_stride, cur.data(), cur_stride,
               ff.g_ptr(), ff.da_ptr(), ff.db_ptr(), ow, oh, ff.ps16,
               img_w, img_h, t, ris, ref);

  const uint8_t CANARY = 0x3C;
  std::vector<uint8_t> out_buf((size_t)img_h * (size_t)out_stride + 256u, CANARY);
  uint8_t* out_ptr = out_buf.data() + 128u;
  std::vector<uint8_t> vtcm(vtcm_bytes, 0);

  auto scan = [&](tf_gen::GenCtx& c) {   // the motion scan, as the engine runs it before gen_ctx_init
    const int n = tf_gen::gen_reach_begin(c, ff.g_ptr(), ff.da_ptr(), ow, oh, ff.ps16, t);
    for (int k = n - 1; k >= 0; k--) tf_gen::gen_reach_rows(c, k);
    if (n > 0) c.rch.valid = 1;
  };
  auto ctx = std::make_unique<tf_gen::GenCtx>();
  scan(*ctx);
  const bool ok = tf_gen::gen_ctx_init(*ctx, prev.data(), prev_stride, cur.data(), cur_stride,
                                       out_ptr, out_stride, img_w, img_h,
                                       ff.g_ptr(), ff.da_ptr(), ff.db_ptr(), ow, oh, ff.ps16,
                                       t, ris, vtcm.data(), vtcm.size(), threads);
  CHECK(ok, "%s: gen_ctx_init failed (vtcm=%zu)", name, vtcm_bytes);
  if (!ok) return;

  run_gen(ctx.get(), threads);

  // Check canary bytes before, in row padding, and after output buffer
  int canary_bad = 0;
  for (size_t i = 0; i < 128u; i++) {
    if (out_buf[i] != CANARY || out_buf[128u + (size_t)img_h * (size_t)out_stride + i] != CANARY) canary_bad++;
  }
  for (int y = 0; y < img_h; y++) {
    const uint8_t* pad = out_ptr + (size_t)y * (size_t)out_stride + (size_t)img_w * 4u;
    for (int b = img_w * 4; b < out_stride; b++)
      if (pad[b - img_w * 4] != CANARY) canary_bad++;
  }
  CHECK(canary_bad == 0, "%s: output canary corrupted (%d bytes)", name, canary_bad);

  // Compare against single-threaded run to prove 100% thread-safety & determinism
  if (threads > 1) {
    std::vector<uint8_t> out_st((size_t)img_h * (size_t)out_stride, 0);
    auto ctx1 = std::make_unique<tf_gen::GenCtx>();
    scan(*ctx1);
    CHECK(tf_gen::gen_ctx_init(*ctx1, prev.data(), prev_stride, cur.data(), cur_stride,
                               out_st.data(), out_stride, img_w, img_h,
                               ff.g_ptr(), ff.da_ptr(), ff.db_ptr(), ow, oh, ff.ps16,
                               t, ris, vtcm.data(), vtcm.size(), 1),
          "%s: single-thread init failed", name);
    tf_gen::gen_worker_loop(ctx1.get(), 0);
    int st_diff = 0;
    for (int y = 0; y < img_h; y++)
      if (std::memcmp(out_ptr + (size_t)y * out_stride, out_st.data() + (size_t)y * out_stride, (size_t)img_w * 4u) != 0)
        st_diff++;
    CHECK(st_diff == 0, "%s: multi-thread vs single-thread differed on %d rows", name, st_diff);
  }

  // Numerical accuracy vs exact double reference
  int max_diff = 0;
  double mse_sum = 0.0;
  const uint64_t total_ch = (uint64_t)img_w * (uint64_t)img_h * 4u;
  for (int y = 0; y < img_h; y++) {
    const uint8_t* row = out_ptr + (size_t)y * (size_t)out_stride;
    const uint8_t* rrow = ref.data() + (size_t)y * (size_t)img_w * 4u;
    for (int i = 0; i < img_w * 4; i++) {
      const int d = std::abs((int)row[i] - (int)rrow[i]);
      if (d > max_diff) max_diff = d;
      mse_sum += (double)(d * d);
    }
  }
  const double mse = mse_sum / (double)total_ch;
  const double psnr = (mse > 0.0) ? (10.0 * std::log10(255.0 * 255.0 / mse)) : 99.99;

  CHECK(max_diff <= 2, "%s: max_diff=%d > 2 (psnr=%.2f dB)", name, max_diff, psnr);
  CHECK(psnr > 50.0, "%s: psnr=%.2f dB <= 50 dB (max_diff=%d)", name, psnr, max_diff);
  // A window per image moves where an image's samples leave the centred window; then far fewer pixels take the DDR
  // repair than with the centred windows (the same generate without the motion scan)
  const uint32_t ddr_px = ctx->host_ddr_px;
  uint32_t ddr_px_centred = ddr_px;
  if (pat == PAT_PAN || pat == PAT_PAN_TURN || pat == PAT_PAN_HUD) {
    CHECK(ctx->n_shifted > 0, "%s: no window moved", name);
    std::vector<uint8_t> out_c((size_t)img_h * (size_t)out_stride, 0);
    auto ctxc = std::make_unique<tf_gen::GenCtx>();
    CHECK(tf_gen::gen_ctx_init(*ctxc, prev.data(), prev_stride, cur.data(), cur_stride,
                               out_c.data(), out_stride, img_w, img_h,
                               ff.g_ptr(), ff.da_ptr(), ff.db_ptr(), ow, oh, ff.ps16,
                               t, ris, vtcm.data(), vtcm.size(), 1),
          "%s: centred init failed", name);
    tf_gen::gen_worker_loop(ctxc.get(), 0);
    CHECK(ctxc->n_shifted == 0, "%s: windows moved without the scan", name);
    ddr_px_centred = ctxc->host_ddr_px;
    CHECK(ddr_px_centred > 0 && (uint64_t)ddr_px * 4u < (uint64_t)ddr_px_centred,
          "%s: %u pixels repaired from DDR with the windows moved, %u centred", name, ddr_px, ddr_px_centred);
    int same = 0;   // the same picture either way (each pixel exact or within the HVX path's rounding)
    for (int y = 0; y < img_h; y++)
      for (int b = 0; b < img_w * 4; b++) {
        const int dv = (int)out_ptr[(size_t)y * out_stride + b] - (int)out_c[(size_t)y * out_stride + b];
        if (dv >= -2 && dv <= 2) same++;
      }
    CHECK(same == img_w * img_h * 4, "%s: %d bytes differ by more than 2 from the centred windows' output", name,
          img_w * img_h * 4 - same);
  }
  if (pat == PAT_EXTREME_LOGITS)   // +-10 px: every sample inside the centred windows
    CHECK(ctx->n_shifted == 0, "%s: %d windows moved", name, ctx->n_shifted);
  std::printf("  gen %-28s [%dx%d ow=%dx%d t=%.3f ris=%.3f R=%d/%d core=%d halo=%d T=%d]: max_diff=%d PSNR=%.2f dB, "
              "%d windows moved, %u px from DDR (%u centred)\n",
              name, img_w, img_h, ow, oh, t, ris, ctx->R, ctx->R_db, ctx->core_h, ctx->halo, threads, max_diff, psnr,
              ctx->n_shifted, ddr_px, ddr_px_centred);

  // Verify pre-rotated portrait output (out_rot = 1 [90 CW] and 3 [270 CW]) bit-exact against unrotated out_ptr.
  for (int rot : {1, 3}) {
    const int rot_stride = img_h * 4 + 64;
    const size_t rot_bytes = (size_t)img_w * (size_t)rot_stride;
    std::vector<uint8_t> rot_buf(128u + rot_bytes + 128u, CANARY);
    uint8_t* rot_ptr = rot_buf.data() + 128u;
    const int strip_stride = (int)tf_gen::round128((size_t)img_w * 4u);
    std::vector<uint8_t> strip_buf(128u + (size_t)128u * (size_t)strip_stride, 0);
    uint8_t* strip_ptr = (uint8_t*)(((uintptr_t)strip_buf.data() + 127u) & ~(uintptr_t)127u);

    auto rctx = std::make_unique<tf_gen::GenCtx>();
    scan(*rctx);
    const bool rok = tf_gen::gen_ctx_init(*rctx, prev.data(), prev_stride, cur.data(), cur_stride,
                                          rot_ptr, rot_stride, img_w, img_h,
                                          ff.g_ptr(), ff.da_ptr(), ff.db_ptr(), ow, oh, ff.ps16,
                                          t, ris, vtcm.data(), vtcm.size(), threads,
                                          nullptr, 0, nullptr, rot, strip_ptr, strip_stride);
    CHECK(rok, "%s rot=%d: gen_ctx_init failed", name, rot);
    if (!rok) continue;
    run_gen(rctx.get(), threads);

    int r_canary = 0;
    for (size_t i = 0; i < 128u; i++)
      if (rot_buf[i] != CANARY || rot_buf[128u + rot_bytes + i] != CANARY) r_canary++;
    for (int py = 0; py < img_w; py++) {
      const uint8_t* pad = rot_ptr + (size_t)py * (size_t)rot_stride + (size_t)img_h * 4u;
      for (int b = img_h * 4; b < rot_stride; b++) if (pad[b - img_h * 4] != CANARY) r_canary++;
    }
    CHECK(r_canary == 0, "%s rot=%d: canary corrupted (%d bytes)", name, rot, r_canary);
    if (pat == PAT_PAN || pat == PAT_PAN_TURN || pat == PAT_PAN_HUD) {   // the Thor's layout moves its windows too
      CHECK(rctx->n_shifted > 0, "%s rot=%d: no window moved", name, rot);
      CHECK((uint64_t)rctx->host_ddr_px * 4u < (uint64_t)ddr_px_centred,
            "%s rot=%d: %u pixels repaired from DDR (%u centred, unrotated)", name, rot, rctx->host_ddr_px,
            ddr_px_centred);
      std::printf("      rot=%d [core=%d halo=%d]: %d windows moved, %u px from DDR\n", rot, rctx->core_h, rctx->halo,
                  rctx->n_shifted, rctx->host_ddr_px);
    }

    int r_diff = 0, r_max_ch = 0;
    for (int y = 0; y < img_h; y++) {
      const uint8_t* sr = out_ptr + (size_t)y * (size_t)out_stride;
      const int px = (rot == 1) ? (img_h - 1 - y) : y;
      for (int x = 0; x < img_w; x++) {
        const int py = (rot == 1) ? x : (img_w - 1 - x);
        const uint8_t* gp = rot_ptr + (size_t)py * (size_t)rot_stride + (size_t)px * 4u;
        const uint8_t* sp = sr + (size_t)x * 4u;
        if (memcmp(gp, sp, 4) != 0) {
          r_diff++;
          for (int c = 0; c < 4; c++) {
            const int d = std::abs((int)gp[c] - (int)sp[c]);
            if (d > r_max_ch) r_max_ch = d;
          }
        }
      }
    }
    // Rotated path uses core_h=32 (halo=48 vs unrotated halo=40), so extreme vertical motion
    // at 40..48px stays on the in-ring fast path instead of OOB scalar repair (<=1 LSB).
    if (rctx->halo == ctx->halo) {
      CHECK(r_diff == 0, "%s rot=%d: differed from unrotated on %d pixels (max_ch=%d)", name, rot, r_diff, r_max_ch);
    } else {
      CHECK(r_max_ch <= 1, "%s rot=%d: halo=%d vs %d max channel diff=%d (>1)", name, rot, rctx->halo, ctx->halo, r_max_ch);
    }

    // Also verify rot_rgba_full_slab (used by real_rot / rot_cur_task) bit-exact with canaries across `threads`.
    std::fill(rot_buf.begin(), rot_buf.end(), CANARY);
    {
      const int max_t = (img_w + 31) >> 5;
      const int n_rt = threads < max_t ? threads : (max_t > 0 ? max_t : 1);
      std::vector<std::thread> fpool;
      for (int w = 0; w < n_rt; w++) {
        fpool.emplace_back([&, w, n_rt]() {
          int x0 = 0, x1 = 0;
          tf_rot::rot_x_slab(w, n_rt, img_w, x0, x1);
          tf_rot::rot_rgba_full_slab(cur.data(), cur_stride, img_w, img_h,
                                     rot_ptr, rot_stride, rot, x0, x1, false);
        });
      }
      for (auto& th : fpool) th.join();
    }
    int f_canary = 0, f_diff = 0;
    for (size_t i = 0; i < 128u; i++)
      if (rot_buf[i] != CANARY || rot_buf[128u + rot_bytes + i] != CANARY) f_canary++;
    for (int py = 0; py < img_w; py++) {
      const uint8_t* pad = rot_ptr + (size_t)py * (size_t)rot_stride + (size_t)img_h * 4u;
      for (int b = img_h * 4; b < rot_stride; b++) if (pad[b - img_h * 4] != CANARY) f_canary++;
    }
    for (int y = 0; y < img_h; y++) {
      const uint32_t* sr = (const uint32_t*)(cur.data() + (size_t)y * (size_t)cur_stride);
      const int px = (rot == 1) ? (img_h - 1 - y) : y;
      for (int x = 0; x < img_w; x++) {
        const int py = (rot == 1) ? x : (img_w - 1 - x);
        const uint32_t got = *(const uint32_t*)(rot_ptr + (size_t)py * (size_t)rot_stride + (size_t)px * 4u);
        if (got != sr[x]) f_diff++;
      }
    }
    CHECK(f_canary == 0, "%s rot=%d full_slab: canary corrupted (%d bytes)", name, rot, f_canary);
    CHECK(f_diff == 0, "%s rot=%d full_slab: differed on %d pixels", name, rot, f_diff);
  }
}

// Verify exact VTCM layout math matching frame_open() for 1080p/1536x864/720p/1440p at 4, 6, 8 threads
void test_vtcm_layout_math() {
  constexpr uint32_t MB = 1u << 20, PAGE = 4 * MB, TOTAL = 8 * MB, VSLACK = 1024;
  auto round128 = [](size_t n) { return (n + 127u) & ~(size_t)127u; };
  auto mask_bytes = [](int wm, int hm) -> size_t {
    return fc::mask_storage_bytes(fc::mask_region(fc::mask_stride(wm), hm));
  };

  struct Cfg { const char* name; int fw, fh; int threads; };
  const Cfg cfgs[] = {
    {"720p_1.0_T4",  1280, 720,  4}, {"720p_1.0_T6",  1280, 720,  6}, {"720p_1.0_T8",  1280, 720,  8},
    {"1080p_0.8_T4", 1536, 864,  4}, {"1080p_0.8_T6", 1536, 864,  6}, {"1080p_0.8_T8", 1536, 864,  8},
    {"1080p_1.0_T4", 1920, 1080, 4}, {"1080p_1.0_T6", 1920, 1080, 6}, {"1080p_1.0_T8", 1920, 1080, 8},
    {"1440p_0.75_T8",1920, 1080, 8},
  };
  for (const auto& c : cfgs) {
    int w[7], h[7], w1[7];
    for (int L = 0; L < 7; L++) {
      const int h0 = c.fh >> L, w0 = c.fw >> L;
      const int h1 = (h0 + 1) / 2; w1[L] = (w0 + 1) / 2;
      h[L] = (h1 + 1) / 2; w[L] = (w1[L] + 1) / 2;
    }
    uint32_t o = 0;
    auto take = [&](size_t n) { uint32_t r = o; o += (uint32_t)((n + VSLACK + 127u) & ~(size_t)127u); return r; };
    for (int k = 0; k < 3; k++) take(pass0_pad_bytes(w[0], h[0]));
    CHECK(o <= PAGE, "VTCM %s: l0_slot overflow (%u > %u)", c.name, o, PAGE);
    take(mask_bytes(w[0], h[0]));
    take(delta5_coarse_bytes(w[1], h[1]));
    take(delta5_coarse_bytes(w[1], h[1]));
    const bool l0_in_page0 = (o <= PAGE);
    o = PAGE;
    for (int s = 0; s < 2; s++)
      for (int L = 1; L < 7; L++) take(pass0_pad_bytes(w[L], h[L]));
    if (!l0_in_page0) take(mask_bytes(w[0], h[0]));
    for (int L = 1; L < 7; L++) take(mask_bytes(w[0] >> (L < 6 ? L : 5), h[0] >> (L < 6 ? L : 5)));
    const uint32_t gen_off = o;
    const uint32_t gen_bytes = TOTAL - gen_off;
    if (!l0_in_page0) { take(delta5_coarse_bytes(w[1], h[1])); take(delta5_coarse_bytes(w[1], h[1])); }
    take(delta5_coarse_bytes(w[2], h[2])); take(delta5_coarse_bytes(w[2], h[2]));
    take((size_t)c.threads * (182u + 4u + 32u) * 128u);
    size_t ws = beta_scratch_bytes(w[0]);
    for (int L = 0; L < 7; L++) ws = std::max(ws, alpha_scratch_bytes(w1[L], w[L]));
    const uint32_t work_bytes = (uint32_t)(round128(ws) + round128(8u * 128u + 1152u) + 128u);
    o += (uint32_t)c.threads * work_bytes;
    CHECK(o <= TOTAL, "VTCM %s: page 1 overflow (%u > %u)", c.name, o, TOTAL);
    CHECK(gen_bytes >= (2500u * 1024u), "VTCM %s: gen_vtcm_bytes=%u too small", c.name, gen_bytes);
    std::printf("  vtcm %-14s: l0_p0=%d end=%u/%u (slack %u KB) gen_arena=%.2f MB\n",
                c.name, l0_in_page0 ? 1 : 0, o, TOTAL, (TOTAL - o) / 1024u, (double)gen_bytes / (double)MB);
  }

  // 4 MB VTCM cascade (Snapdragon 8s Gen 3 / SM8635) matching frame_open()
  constexpr uint32_t TOTAL_4M = 4 * MB;
  struct Cfg4 { const char* name; int fw, fh; int threads; int expect_mode; int expect_ovl; };
  const Cfg4 cfgs4[] = {
    {"4M_720p_T2",      1280,  720, 2, 1, 0}, {"4M_720p_T4",      1280,  720, 4, 1, 0}, {"4M_720p_T6",      1280,  720, 6, 1, 0},
    {"4M_1080p0.75_T4", 1440,  810, 4, 1, 0}, {"4M_1080p0.8_T4",  1536,  864, 4, 1, 0}, {"4M_1080p0.8_T6",  1536,  864, 6, 1, 0},
    {"4M_900p_T4",      1600,  900, 4, 1, 0},
    {"4M_1080p_T2",     1920, 1080, 2, 1, 0}, {"4M_1080p_T4",     1920, 1080, 4, 1, 1}, {"4M_1080p_T6",     1920, 1080, 6, 1, 1},
    {"4M_1920x1200_T4", 1920, 1200, 4, 2, 1}, {"4M_2160x1080_T4", 2160, 1080, 4, 2, 1},
    {"4M_2400x1080_T4", 2400, 1080, 4, 2, 1}, {"4M_2560x1080_T4", 2560, 1080, 4, 2, 1},
    {"4M_2048x1152_T4", 2048, 1152, 4, 2, 1}, {"4M_2560x1080_T6", 2560, 1080, 6, 2, 1},
    // Four workers, staged L0. The second case exceeds the lease by exactly 256 bytes.
    {"4M_2604x1080_T4", 2604, 1080, 4, 2, 1}, {"4M_2608x1080_T4", 2608, 1080, 4, 0, 0},
  };
  for (const auto& c : cfgs4) {
    int w[7], h[7];
    for (int L = 0; L < 7; L++) {
      const int h0 = c.fh >> L, w0 = c.fw >> L;
      const int h1 = (h0 + 1) / 2, w1 = (w0 + 1) / 2;
      h[L] = (h1 + 1) / 2; w[L] = (w1 + 1) / 2;
    }
    uint32_t o = 0;
    auto take = [&](size_t n) { uint32_t r = o; o += (uint32_t)((n + VSLACK + 127u) & ~(size_t)127u); return r; };
    const uint32_t bvt_stride = (uint32_t)round128(8u * 128u + 1152u);
    take((size_t)c.threads * (182u + 4u + 32u) * 128u);
    take((size_t)c.threads * bvt_stride);
    const uint32_t scratch = o;
    for (int k = 0; k < 2; k++) take(pass0_pad_bytes(w[0], h[0]));
    for (int s = 0; s < 2; s++)
      for (int L = 1; L < 7; L++) take(pass0_pad_bytes(w[L], h[L]));
    take(mask_bytes(w[0], h[0]));
    const uint32_t o_ap_hi = o;
    for (int L = 1; L < 7; L++) take(mask_bytes(w[0] >> (L < 6 ? L : 5), h[0] >> (L < 6 ? L : 5)));
    const uint32_t o_after_ap = o;
    take(delta5_coarse_bytes(w[2], h[2])); take(delta5_coarse_bytes(w[2], h[2]));
    const uint32_t o_co1_end = o;
    take(delta5_coarse_bytes(w[1], h[1])); take(delta5_coarse_bytes(w[1], h[1]));
    const uint32_t o_disj = o;

    int mode = 0, ovl = 0;
    uint32_t end = 0, gen_tail = 0;
    if (o_disj <= TOTAL_4M) {
      // With disjoint regions the gather and beta scratch follows the persistent masks.
      mode = 1; ovl = 0; end = o_disj; gen_tail = TOTAL_4M - (o_after_ap - scratch);
    } else {
      o = o_ap_hi;
      take(delta5_coarse_bytes(w[1], h[1])); take(delta5_coarse_bytes(w[1], h[1]));
      const uint32_t o_ovl = std::max(o_co1_end, o);
      if (o_ovl <= TOTAL_4M) {
        mode = 1; ovl = 1; end = o_ovl; gen_tail = TOTAL_4M - (o_ap_hi - scratch);
      } else {
        o = scratch;
        for (int s = 0; s < 2; s++)
          for (int L = 1; L < 7; L++) take(pass0_pad_bytes(w[L], h[L]));
        for (int L = 1; L < 7; L++) take(mask_bytes(w[0] >> (L < 6 ? L : 5), h[0] >> (L < 6 ? L : 5)));
        take(delta5_coarse_bytes(w[2], h[2])); take(delta5_coarse_bytes(w[2], h[2]));
        const uint32_t o_p1 = o;
        o = scratch;
        for (int k = 0; k < 2; k++) take(pass0_pad_bytes(w[0], h[0]));
        take(mask_bytes(w[0], h[0]));
        take(delta5_coarse_bytes(w[1], h[1])); take(delta5_coarse_bytes(w[1], h[1]));
        const uint32_t o_p2 = o;
        end = std::max(o_p1, o_p2);
        mode = 2; ovl = 1; gen_tail = TOTAL_4M;
      }
    }
    if (!c.expect_mode) {
      CHECK(end == TOTAL_4M + 256u, "4M VTCM %s: expected a 256-byte overflow, got end=%u", c.name, end);
      continue;
    }
    CHECK(end <= TOTAL_4M, "4M VTCM %s: overflow (%u > %u)", c.name, end, TOTAL_4M);
    if (end > TOTAL_4M) continue;
    CHECK(mode == c.expect_mode && ovl == c.expect_ovl,
          "4M VTCM %s: got mode=%d ovl=%d, expected %d/%d", c.name, mode, ovl, c.expect_mode, c.expect_ovl);
    std::printf("  vtcm %-16s: mode=%d ovl=%d end=%u/%u (slack %u KB) tail=%u KB\n",
                c.name, mode, ovl, end, TOTAL_4M, (TOTAL_4M - end) / 1024u, gen_tail / 1024u);
  }
}

void test_hold_agreement() {
  auto ctx = std::make_unique<tf_gen::GenCtx>();
  const uint8_t a[4] = {255, 255, 255, 0};
  uint8_t b[4] = {255, 255, 255, 255};
  ctx->prev = a;
  ctx->cur = b;
  ctx->bac_exp_lut8 = tf_bac::kBacRun4V2.exp_lut;
  for (int c = 0; c < 3; ++c) {
    for (int d = 0; d <= 255; ++d) {
      b[c] = static_cast<uint8_t>(255 - d);
      for (int w = 0; w <= 255; ++w) {
        const uint8_t weight = static_cast<uint8_t>(w);
        uint8_t px[4] = {0, 0, 0, 71};
        tf_gen::bac_blend_scalar_px(*ctx, 0, 0, &weight, px);
        const int eff = d ? (w * ctx->bac_exp_lut8[d] * 257 + 32768) >> 16 : std::min(255, 17 * w / 16);
        // The other two channels interpolate from black to white, exposing the exact effective weight.
        CHECK(px[(c + 1) % 3] == eff && px[(c + 2) % 3] == eff && px[3] == 71,
              "hold c=%d delta=%d mask=%d expected=%d", c, d, w, eff);
      }
    }
    b[c] = 255;
  }
}

void test_bacteria_hvx() {
  const int W = 320, H = 180, threads = 4;
  const int qw = W >> 2, qh = H >> 2;
  const int stride = W * 4;
  std::vector<uint8_t> prev((size_t)H * stride), cur((size_t)H * stride);
  // Moving background across whole frame + high-contrast static HUD box in top-left [16..112) x [16..64).
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      const bool hud = (x >= 16 && x < 112 && y >= 16 && y < 64);
      const uint8_t pr = hud ? (uint8_t)(((x ^ y) & 8) ? 240 : 30) : (uint8_t)((x * 5 + y * 3) & 255);
      const uint8_t pg = hud ? (uint8_t)(((x + y) & 4) ? 220 : 40) : (uint8_t)((x * 3 + y * 7) & 255);
      const uint8_t pb = hud ? 250 : (uint8_t)((x * 7 + y * 2) & 255);
      const uint8_t cr = hud ? pr : (uint8_t)(((x + 40) * 5 + (y + 20) * 3) & 255);
      const uint8_t cg = hud ? pg : (uint8_t)(((x + 40) * 3 + (y + 20) * 7) & 255);
      const uint8_t cb = hud ? pb : (uint8_t)(((x + 40) * 7 + (y + 20) * 2) & 255);
      uint8_t* p = prev.data() + (size_t)y * stride + (size_t)x * 4;
      uint8_t* c = cur.data()  + (size_t)y * stride + (size_t)x * 4;
      p[0] = pr; p[1] = pg; p[2] = pb; p[3] = 255;
      c[0] = cr; c[1] = cg; c[2] = cb; c[3] = 255;
    }
  }
  const size_t sb = tf_bac::bac_state_bytes(W, H);
  std::vector<uint8_t> h0(sb, 128), h1(sb, 128);
  std::vector<uint8_t> vtcm(3100u * 1024u, 0);
  auto bctx = std::make_unique<tf_bac::BacCtxV2>();
  // Run 3 recurrent steps so the micro-CNN state converges on the static HUD region.
  for (int step = 0; step < 3; step++) {
    uint8_t* hin  = (step & 1) ? h1.data() : h0.data();
    uint8_t* hout = (step & 1) ? h0.data() : h1.data();
    CHECK(tf_bac::bac_v2_ctx_init(*bctx, &tf_bac::kBacRun4V2, 2, W, H, threads, hin, hout, vtcm.data(), vtcm.size()),
          "bac_v2_ctx_init step %d failed", step);
    bctx->prev = prev.data(); bctx->prev_stride = stride;
    bctx->cur  = cur.data();  bctx->cur_stride  = stride;
    for (int qy = 0; qy < qh; qy++) tf_bac::bac_v2_pool_qrow(*bctx, qy);
    std::vector<std::thread> pool;
    for (int w = 0; w < threads; w++) {
      const int y0 = (qh * w) / threads, y1 = (qh * (w + 1)) / threads;
      pool.emplace_back([&, y0, y1, w]() { tf_bac::bac_v2_cnn_band(*bctx, y0, y1, w); });
    }
    for (auto& th : pool) th.join();
  }
  // Verify w4 strongly distinguishes the static HUD region from the moving background.
  double hud_sum = 0, bg_sum = 0;
  int hud_n = 0, bg_n = 0;
  for (int qy = 0; qy < qh; qy++) {
    const uint8_t* row = bctx->w4_vtcm + (size_t)qy * (size_t)bctx->w4_vstride;
    for (int qx = 0; qx < qw; qx++) {
      if (qx >= 6 && qx < 26 && qy >= 6 && qy < 14) { hud_sum += row[qx]; hud_n++; }
      else if (qx >= 40 && qy >= 24) { bg_sum += row[qx]; bg_n++; }
    }
  }
  const double hud_mean = hud_sum / hud_n, bg_mean = bg_sum / bg_n;
  CHECK(hud_mean > bg_mean + 40.0, "BacterIA HUD separation too weak: hud=%.1f bg=%.1f", hud_mean, bg_mean);

  // Verify fused Stage 3 generate with BacterIA both unrotated (rot=0) and pre-rotated (rot=1,3) bit-exact!
  const int ow = W / 4, oh = H / 4;
  auto ff = make_flow_fields(ow, oh, PAT_SMOOTH_AND_BORDER, 0xCAFEBABEull);
  const size_t gen_arena = vtcm.size() - bctx->w4_reserve_bytes;
  std::vector<uint8_t> out0((size_t)H * stride, 0);
  auto g0 = std::make_unique<tf_gen::GenCtx>();
  CHECK(tf_gen::gen_ctx_init(*g0, prev.data(), stride, cur.data(), stride,
                             out0.data(), stride, W, H,
                             ff.g_ptr(), ff.da_ptr(), ff.db_ptr(), ow, oh, ff.ps16,
                             0.5f, 1.0f, vtcm.data(), gen_arena, threads,
                             bctx->w4_vtcm, bctx->w4_vstride, tf_bac::kBacRun4V2.exp_lut),
        "fused gen_ctx_init rot=0 failed");
  run_gen(g0.get(), threads);
  for (int rot : {1, 3}) {
    const int rot_stride = H * 4 + 64;
    std::vector<uint8_t> rbuf(128u + (size_t)W * rot_stride + 128u, 0xA5);
    uint8_t* rptr = rbuf.data() + 128u;
    const int sstride = (int)tf_gen::round128((size_t)W * 4u);
    std::vector<uint8_t> sbuf(128u + 128u * sstride, 0);
    uint8_t* sptr = (uint8_t*)(((uintptr_t)sbuf.data() + 127u) & ~(uintptr_t)127u);
    auto gr = std::make_unique<tf_gen::GenCtx>();
    CHECK(tf_gen::gen_ctx_init(*gr, prev.data(), stride, cur.data(), stride,
                               rptr, rot_stride, W, H,
                               ff.g_ptr(), ff.da_ptr(), ff.db_ptr(), ow, oh, ff.ps16,
                               0.5f, 1.0f, vtcm.data(), gen_arena, threads,
                               bctx->w4_vtcm, bctx->w4_vstride, tf_bac::kBacRun4V2.exp_lut,
                               rot, sptr, sstride),
          "fused gen_ctx_init rot=%d failed", rot);
    run_gen(gr.get(), threads);
    int diff = 0;
    for (int y = 0; y < H; y++) {
      const int px = (rot == 1) ? (H - 1 - y) : y;
      for (int x = 0; x < W; x++) {
        const int py = (rot == 1) ? x : (W - 1 - x);
        if (memcmp(rptr + (size_t)py * rot_stride + (size_t)px * 4,
                   out0.data() + (size_t)y * stride + (size_t)x * 4, 4) != 0) diff++;
      }
    }
    CHECK(diff == 0, "fused BacterIA rot=%d differed from rot=0 on %d px", rot, diff);
  }
  std::printf("  bacteria_hvx [320x180 T=4]: hud_w4=%.1f bg_w4=%.1f fused rot=0/1/3 exact\n", hud_mean, bg_mean);

  // Split VTCM (~24 KB) + DDR scratch + DDR w4 must match all-VTCM bit-for-bit across recurrent steps and fused gen!
  {
    const size_t vmin = tf_bac::bac_v2_vtcm_min_bytes(threads);
    CHECK(vmin <= 32u * 1024u, "bac_v2_vtcm_min_bytes(%d)=%zu > 32 KB", threads, vmin);
    std::vector<uint8_t> vt_small(32u * 1024u + 256u, 0);
    uint8_t* vt_p = (uint8_t*)(((uintptr_t)vt_small.data() + 127u) & ~(uintptr_t)127u);
    const size_t ddr_b = tf_bac::bac_v2_ddr_scratch_bytes(W, H, threads);
    const size_t w4_b = tf_bac::bac_v2_w4_bytes(W, H);
    const int w4_s = (int)tf_bac::round128((size_t)(W >> 2) + 64u);
    std::vector<uint8_t> ddr_scr(ddr_b + 256u, 0), w4_ddr_buf(w4_b + 256u, 0);
    uint8_t* ddr_p = (uint8_t*)(((uintptr_t)ddr_scr.data() + 127u) & ~(uintptr_t)127u);
    uint8_t* w4_p = (uint8_t*)(((uintptr_t)w4_ddr_buf.data() + 127u) & ~(uintptr_t)127u);
    std::vector<uint8_t> hs0(sb, 128), hs1(sb, 128);
    auto sctx = std::make_unique<tf_bac::BacCtxV2>();
    for (int step = 0; step < 3; step++) {
      uint8_t* hin = (step & 1) ? hs1.data() : hs0.data();
      uint8_t* hout = (step & 1) ? hs0.data() : hs1.data();
      CHECK(tf_bac::bac_v2_ctx_init_split(*sctx, &tf_bac::kBacRun4V2, 2, W, H, threads, hin, hout,
                                          vt_p, 32u * 1024u, ddr_p, ddr_b, w4_p, w4_s),
            "bac_v2_ctx_init_split step %d failed", step);
      sctx->prev = prev.data(); sctx->prev_stride = stride;
      sctx->cur = cur.data(); sctx->cur_stride = stride;
      for (int qy = 0; qy < qh; qy++) tf_bac::bac_v2_pool_qrow(*sctx, qy);
      std::vector<std::thread> pool;
      for (int w = 0; w < threads; w++) {
        const int y0 = (qh * w) / threads, y1 = (qh * (w + 1)) / threads;
        pool.emplace_back([&, y0, y1, w]() { tf_bac::bac_v2_cnn_band(*sctx, y0, y1, w); });
      }
      for (auto& th : pool) th.join();
    }
    int w4_diff = 0;
    for (int qy = 0; qy < qh; qy++)
      for (int qx = 0; qx < qw; qx++)
        if (sctx->w4_vtcm[(size_t)qy * sctx->w4_vstride + qx] != bctx->w4_vtcm[(size_t)qy * bctx->w4_vstride + qx]) w4_diff++;
    CHECK(w4_diff == 0, "split BacterIA w4 differed from all-VTCM on %d pixels", w4_diff);
    CHECK(std::memcmp(hs0.data(), h0.data(), sb) == 0 && std::memcmp(hs1.data(), h1.data(), sb) == 0,
          "split BacterIA recurrent state differed from all-VTCM");

    // Fused gen reading DDR w4 must match all-VTCM fused gen bit-for-bit
    std::vector<uint8_t> out_ddr((size_t)H * stride, 0);
    auto gd = std::make_unique<tf_gen::GenCtx>();
    CHECK(tf_gen::gen_ctx_init(*gd, prev.data(), stride, cur.data(), stride,
                               out_ddr.data(), stride, W, H,
                               ff.g_ptr(), ff.da_ptr(), ff.db_ptr(), ow, oh, ff.ps16,
                               0.5f, 1.0f, vtcm.data(), vtcm.size(), threads,
                               sctx->w4_vtcm, sctx->w4_vstride, tf_bac::kBacRun4V2.exp_lut),
          "fused gen_ctx_init with DDR w4 failed");
    run_gen(gd.get(), threads);
    CHECK(std::memcmp(out_ddr.data(), out0.data(), out0.size()) == 0,
          "fused gen with DDR w4 differed from VTCM w4");

    // Verify split BacterIA init at 1080p and 1440p with only 32 KB VTCM
    for (auto res : {std::pair<int,int>{1920, 1080}, std::pair<int,int>{2560, 1440}}) {
      const size_t sb2 = tf_bac::bac_state_bytes(res.first, res.second);
      const size_t db2 = tf_bac::bac_v2_ddr_scratch_bytes(res.first, res.second, 6);
      const size_t wb2 = tf_bac::bac_v2_w4_bytes(res.first, res.second);
      const int w4_s2 = (int)tf_bac::round128((size_t)(res.first >> 2) + 64u);
      std::vector<uint8_t> dh(sb2, 128), dd(db2 + 256u, 0), dw(wb2 + 256u, 0);
      uint8_t* dp = (uint8_t*)(((uintptr_t)dd.data() + 127u) & ~(uintptr_t)127u);
      uint8_t* wp = (uint8_t*)(((uintptr_t)dw.data() + 127u) & ~(uintptr_t)127u);
      auto b2 = std::make_unique<tf_bac::BacCtxV2>();
      CHECK(tf_bac::bac_v2_ctx_init_split(*b2, &tf_bac::kBacRun4V2, 2, res.first, res.second, 6,
                                          dh.data(), dh.data(), vt_p, 32u * 1024u, dp, db2, wp, w4_s2),
            "bac_v2_ctx_init_split %dx%d T=6 failed", res.first, res.second);
    }
    std::printf("  bacteria_hvx_split [320x180 T=4, 1080p/1440p T=6]: vtcm_min=%zu B, bit-exact with all-VTCM\n", vmin);
  }
}

void test_gen_4mb_vtcm() {
  constexpr size_t FULL_4M = 4u << 20;
  std::vector<uint8_t> vbuf(FULL_4M + 256u, 0);
  uint8_t* vt = (uint8_t*)(((uintptr_t)vbuf.data() + 127u) & ~(uintptr_t)127u);
  struct Case { const char* name; int w, h, ow, oh, threads, expect_R; };
  const Case cases[] = {
    {"4M_1080p_T4", 1920, 1080, 480, 270, 4, 128},
    {"4M_1440p_T4", 2560, 1440, 480, 270, 4, 128},
    {"4M_4K_T4",    3840, 2160, 480, 270, 4,  64},
  };
  for (const auto& c : cases) {
    const int ps16 = plane_stride_u16_ref(c.ow);
    std::vector<uint8_t> dummy_img(64, 0), dummy_flow(64, 0);
    const size_t w4_b = tf_bac::bac_v2_w4_bytes(c.w, c.h);
    std::vector<uint8_t> w4_ddr(w4_b + 256u, 0);
    uint8_t* w4_p = (uint8_t*)(((uintptr_t)w4_ddr.data() + 127u) & ~(uintptr_t)127u);
    const int w4_s = (int)tf_gen::round128((size_t)(c.w >> 2) + 64u);
    for (int rot : {0, 1}) {
      auto ctx = std::make_unique<tf_gen::GenCtx>();
      const int sstride = (int)tf_gen::round128((size_t)c.w * 4u);
      std::vector<uint8_t> strip(rot ? (128u + 128u * (size_t)sstride) : 64u, 0);
      uint8_t* sptr = rot ? (uint8_t*)(((uintptr_t)strip.data() + 127u) & ~(uintptr_t)127u) : nullptr;
      const bool ok = tf_gen::gen_ctx_init(*ctx, dummy_img.data(), c.w * 4, dummy_img.data(), c.w * 4,
                                           dummy_img.data(), rot ? c.h * 4 : c.w * 4, c.w, c.h,
                                           dummy_flow.data(), dummy_flow.data(), dummy_flow.data(),
                                           c.ow, c.oh, ps16, 0.5f, (float)c.w / (float)(c.ow * 4),
                                           vt, FULL_4M, c.threads, w4_p, w4_s, tf_bac::kBacRun4V2.exp_lut,
                                           rot, sptr, rot ? sstride : 0);
      CHECK(ok, "%s rot=%d: gen_ctx_init on 4 MB VTCM failed", c.name, rot);
      if (ok) CHECK(ctx->R == c.expect_R, "%s rot=%d: got R=%d, expected %d", c.name, rot, ctx->R, c.expect_R);
      if (ok && rot == 0)
        std::printf("  gen_4mb %-12s [%dx%d T=%d]: R=%d/%d core=%d halo=%d (DDR w4)\n",
                    c.name, c.w, c.h, c.threads, ctx->R, ctx->R_db, ctx->core_h, ctx->halo);
    }
  }
}

// The HUD hold in a frame whose windows moved: a pan, with a still part on the left that carries the hold's full
// weight. A moved window may not hold the strip's own rows, and the blend reads both images at the pixel's own row.
// The twin reads as the DSP does (GenCtx::host_bac_src): its picture must equal the one blended from DDR, with pixels
// read from the rings and from DDR both. The two controls show that the case can fail: reading the ring's slot
// whatever the window (the DSP's read before the rule), and trusting the slot one row past each end of the window.
void test_hold_pan(const char* name, int img_w, int img_h, int ow, int oh, float t, float ris, MotionPattern pat,
                   int threads, int still_den, size_t vtcm_bytes) {
  const int stride = img_w * 4 + 64;
  auto prev = make_rgba_image(img_w, img_h, stride, 0xA1B2C3D4ull ^ (uint64_t)img_w, 0);
  auto cur  = make_rgba_image(img_w, img_h, stride, 0x55667788ull ^ (uint64_t)img_h, 1);
  const int still_w = (img_w / still_den) & ~3;
  for (int y = 0; y < img_h; y++)
    std::memcpy(cur.data() + (size_t)y * stride, prev.data() + (size_t)y * stride, (size_t)still_w * 4u);
  auto ff = make_flow_fields(ow, oh, pat, 0xDEADBEEFull ^ (uint64_t)(ow * 17 + (int)pat));

  // the weights lie after the generate stage's part of the VTCM, as the engine places them
  const int qw = img_w >> 2, qh = img_h >> 2;
  const int w4_stride = (int)tf_gen::round128((size_t)qw + 64u);
  const size_t w4_bytes = tf_gen::round128((size_t)qh * (size_t)w4_stride);
  std::vector<uint8_t> vbuf(vtcm_bytes + 256u, 0);
  uint8_t* const vt = (uint8_t*)(((uintptr_t)vbuf.data() + 127u) & ~(uintptr_t)127u);
  uint8_t* const w4 = vt + vtcm_bytes - w4_bytes;
  for (int qy = 0; qy < qh; qy++)
    for (int qx = 0; qx < w4_stride; qx++) w4[(size_t)qy * w4_stride + qx] = qx < (still_w >> 2) ? 255 : 0;
  const std::vector<uint8_t> w4_before(w4, w4 + w4_bytes);

  const int sstride = (int)tf_gen::round128((size_t)img_w * 4u);
  std::vector<uint8_t> sbuf(128u + 128u * (size_t)sstride, 0);
  uint8_t* const sptr = (uint8_t*)(((uintptr_t)sbuf.data() + 127u) & ~(uintptr_t)127u);

  struct Run { std::vector<uint8_t> out; int moved = 0, R = 0, R_db = 0; uint32_t px[2][2] = {{0, 0}, {0, 0}}; bool ok = false; };
  auto run = [&](int src, int rot, Run& r) {
    const int out_stride = rot ? img_h * 4 + 64 : stride;
    r.out.assign((size_t)(rot ? img_w : img_h) * (size_t)out_stride, 0x5A);
    auto c = std::make_unique<tf_gen::GenCtx>();
    const int n = tf_gen::gen_reach_begin(*c, ff.g_ptr(), ff.da_ptr(), ow, oh, ff.ps16, t);
    for (int k = 0; k < n; k++) tf_gen::gen_reach_rows(*c, k);
    if (n > 0) c->rch.valid = 1;
    r.ok = tf_gen::gen_ctx_init(*c, prev.data(), stride, cur.data(), stride, r.out.data(), out_stride, img_w, img_h,
                                ff.g_ptr(), ff.da_ptr(), ff.db_ptr(), ow, oh, ff.ps16, t, ris,
                                vt, vtcm_bytes - w4_bytes, threads, w4, w4_stride, tf_bac::kBacRun4V2.exp_lut,
                                rot, rot ? sptr : nullptr, rot ? sstride : 0);
    if (!r.ok) return;
    c->host_bac_src = src;
    run_gen(c.get(), threads);
    r.moved = c->n_shifted; r.R = c->R; r.R_db = c->R_db;
    std::memcpy(r.px, c->host_bac_px, sizeof(r.px));
  };
  auto differ = [](const Run& a, const Run& b) {
    long n = 0;
    for (size_t i = 0; i + 3 < a.out.size(); i += 4)
      if (std::memcmp(a.out.data() + i, b.out.data() + i, 4) != 0) n++;
    return n;
  };
  for (int rot : {0, 1, 3}) {
    Run ddr, dsp, ring, wide;
    run(tf_gen::GEN_HOST_BAC_DDR, rot, ddr);
    run(tf_gen::GEN_HOST_BAC_AS_DSP, rot, dsp);
    run(tf_gen::GEN_HOST_BAC_RING, rot, ring);
    run(tf_gen::GEN_HOST_BAC_WIDE, rot, wide);
    CHECK(ddr.ok && dsp.ok && ring.ok && wide.ok, "%s rot=%d: gen_ctx_init failed", name, rot);
    if (!(ddr.ok && dsp.ok && ring.ok && wide.ok)) return;
    const long n_dsp = differ(ddr, dsp), n_ring = differ(ddr, ring), n_wide = differ(ddr, wide);
    const uint32_t from_ring = dsp.px[0][0] + dsp.px[1][0], from_ddr = dsp.px[0][1] + dsp.px[1][1];
    CHECK(dsp.moved > 0, "%s rot=%d: no window moved", name, rot);
    CHECK(from_ring > 0 && from_ddr > 0, "%s rot=%d: the hold read %u pixels from the rings and %u from DDR", name, rot,
          from_ring, from_ddr);
    CHECK(ddr.px[0][0] + ddr.px[1][0] == 0, "%s rot=%d: the reference read the rings", name, rot);
    CHECK(n_dsp == 0, "%s rot=%d: the hold as the DSP reads it differs from the DDR blend on %ld px", name, rot, n_dsp);
    CHECK(n_ring > 0, "%s rot=%d: reading the slot whatever the window changed no pixel (the case shows nothing)", name, rot);
    CHECK(n_wide > 0, "%s rot=%d: a window one row wider changed no pixel (the case shows nothing)", name, rot);
    std::printf("  hold %-20s rot=%d [%dx%d %zuK R=%d/%d T=%d]: %d windows moved; read %u px from the rings, %u from DDR; "
                "0 px differ; controls: slot always %ld px, one row wider %ld px\n",
                name, rot, img_w, img_h, vtcm_bytes / 1024u, dsp.R, dsp.R_db, threads, dsp.moved, from_ring, from_ddr,
                n_ring, n_wide);
  }
  CHECK(std::memcmp(w4, w4_before.data(), w4_bytes) == 0, "%s: the weights after the generate stage's VTCM changed", name);
}

}  // namespace

int main() {
  std::printf("=== VTCM Layout Verification ===\n");
  test_vtcm_layout_math();

  std::printf("\n=== 255_mipmaps (mip_rgba_hvx.h) Verification ===\n");
  test_mip_case("1080p_1to1_padded",     1920, 1080, 256, 1920, 1080, 1.0f,  6);
  test_mip_case("1080p_scale0.8_padded", 1920, 1080, 128, 1536,  864, 1.25f, 6);
  test_mip_case("720p_scale0.8_padded",  1280,  720,  64, 1024,  576, 1.25f, 4);
  test_mip_case("odd_645x363_1to1",       645,  363,  68,  645,  363, 1.0f,  4);
  test_mip_case("odd_645x363_scaled",     645,  363,  68,  517,  291, 645.0f / 517.0f, 4);

  std::printf("\n=== 256_generate (gen_hvx.h) Verification ===\n");
  constexpr size_t VTCM_ARENA = 3100u * 1024u;  // ~3.03 MB typical gen_vtcm_bytes
  test_gen_case("1080p_t1_2_ris1.0",       1920, 1080, 128, 480, 270, 0.5f,         1.0f,  PAT_SMOOTH_AND_BORDER, 6, VTCM_ARENA);
  test_gen_case("1080p_t1_3_ris1.25",      1920, 1080, 256, 384, 216, 1.0f / 3.0f,  1.25f, PAT_SMOOTH_AND_BORDER, 6, VTCM_ARENA);
  test_gen_case("1080p_t2_3_ris1.25",      1920, 1080, 256, 384, 216, 2.0f / 3.0f,  1.25f, PAT_SMOOTH_AND_BORDER, 8, VTCM_ARENA);
  test_gen_case("720p_t1_4_ris1.25",       1280,  720,  64, 256, 144, 0.25f,        1.25f, PAT_SMOOTH_AND_BORDER, 4, VTCM_ARENA);
  test_gen_case("720p_t3_4_ris1.25",       1280,  720,  64, 256, 144, 0.75f,        1.25f, PAT_SMOOTH_AND_BORDER, 4, VTCM_ARENA);
  test_gen_case("1440p_t1_2_ris1.333",     2560, 1440, 256, 480, 270, 0.5f,  4.0f / 3.0f,  PAT_SMOOTH_AND_BORDER, 6, VTCM_ARENA);
  test_gen_case("odd_645x363_t1_2",         645,  363,  68, 162,  91, 0.5f,         1.0f,  PAT_SMOOTH_AND_BORDER, 4, VTCM_ARENA);
  test_gen_case("extreme_motion_pm120px",   960,  540, 128, 240, 135, 0.5f,         1.0f,  PAT_EXTREME_MOTION,    4, 1500u * 1024u);
  test_gen_case("extreme_logits_pm10",      960,  540,  64, 240, 135, 1.0f / 3.0f,  1.25f, PAT_EXTREME_LOGITS,    4, VTCM_ARENA);
  test_gen_case("pan_pm60_t1_3",            960,  540,  64, 240, 135, 1.0f / 3.0f,  1.25f, PAT_PAN,               4, VTCM_ARENA);
  test_gen_case("pan_pm60_t2_3",            960,  540,  64, 240, 135, 2.0f / 3.0f,  1.25f, PAT_PAN,               4, VTCM_ARENA);
  test_gen_case("pan_turn_720p_t1_3",      1280,  720,  64, 320, 180, 1.0f / 3.0f,  1.25f, PAT_PAN_TURN,          4, VTCM_ARENA);
  test_gen_case("pan_turn_720p_t2_3",      1280,  720,  64, 320, 180, 2.0f / 3.0f,  1.25f, PAT_PAN_TURN,          6, VTCM_ARENA);
  test_gen_case("pan_hud_720p_t1_3",       1280,  720,  64, 320, 180, 1.0f / 3.0f,  1.25f, PAT_PAN_HUD,           4, VTCM_ARENA);
  test_gen_case("pan_hud_720p_t2_3",       1280,  720,  64, 320, 180, 2.0f / 3.0f,  1.25f, PAT_PAN_HUD,           4, VTCM_ARENA);

  std::printf("\n=== BacterIA V2 (bacteria_hvx_v2.h + fused gen) Verification ===\n");
  test_hold_agreement();
  test_bacteria_hvx();

  std::printf("\n=== Full-4MB VTCM Generate Init Verification ===\n");
  test_gen_4mb_vtcm();

  std::printf("\n=== The HUD hold under moved windows ===\n");
  test_hold_pan("pan_540p_t1_3",  960, 540, 240, 135, 1.0f / 3.0f, 1.25f, PAT_PAN,      4, 4, VTCM_ARENA);
  test_hold_pan("pan_540p_t2_3",  960, 540, 240, 135, 2.0f / 3.0f, 1.25f, PAT_PAN,      4, 4, VTCM_ARENA);
  test_hold_pan("turn_720p_t1_3", 1280, 720, 320, 180, 1.0f / 3.0f, 1.25f, PAT_PAN_TURN, 4, 4, VTCM_ARENA);
  test_hold_pan("hud_720p_t2_3",  1280, 720, 320, 180, 2.0f / 3.0f, 1.25f, PAT_PAN_HUD,  4, 8, VTCM_ARENA);
  test_hold_pan("pan_1000w_t1_3", 1000, 540, 250, 135, 1.0f / 3.0f, 1.25f, PAT_PAN,      4, 2, VTCM_ARENA);
  test_hold_pan("pan_540p_1200K", 960, 540, 240, 135, 1.0f / 3.0f, 1.25f, PAT_PAN,      4, 4, 1200u * 1024u);

  std::printf("\nResult: %d failures\n", g_fail);
  return g_fail != 0 ? 1 : 0;
}
