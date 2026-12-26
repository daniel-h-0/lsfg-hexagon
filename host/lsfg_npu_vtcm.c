// SPDX-License-Identifier: GPL-3.0-or-later
// See lsfg_npu_vtcm.h. The names and the order are those of the DSP library's sources, so that the two can be read side by side.
#include "lsfg_npu_vtcm.h"
#include "lsfg_npu.h"

#define MB ((uint64_t)1 << 20)
static uint64_t up128(uint64_t n) { return (n + 127) & ~(uint64_t)127; }
static uint64_t most(uint64_t a, uint64_t b) { return a > b ? a : b; }

// ---- LSFG 3.1: frame_open in dsp/tf_flow.cpp ----
enum { NL = 7, ND = 3, VSLACK = 1024, GDST = 182 + 4 + 2 * 16 };   // levels; those with delta; bytes between regions; gather vectors a worker
static uint64_t take(uint64_t n) { return up128(n + VSLACK); }
static uint64_t plane_u8(uint64_t w) { return 256 + ((4 * w + 511) & ~(uint64_t)511); }   // fc::plane_stride_u8
static uint64_t quarter(uint32_t v, int l) { const uint32_t s = v >> l ? v >> l : 1; return ((s + 1) / 2 + 1) / 2; }   // of level l
static uint64_t pad(uint64_t w, uint64_t h) { return take(2 * up128((h + 10) * (w + 10) * 4) + 256); }       // pass0_pad_bytes
static uint64_t coarse(uint64_t w, uint64_t h) { return 2 * take(2 * up128((h + 2) * (w + 2) * 4) + 256); }   // take_coarse, from the size of the level above
static uint64_t mask(uint64_t w, uint64_t h) { return take(h * ((w + 64) & ~(uint64_t)63) * 2 + 512); }       // chain_mask_bytes
static uint64_t scratch(uint32_t W, uint64_t w0) {   // a worker's rows of alpha and beta
    uint64_t ws = 130 * plane_u8(w0) + 256;
    for (int l = 0; l < NL; l++) {
        const uint32_t s = W >> l ? W >> l : 1;
        const uint64_t p1 = plane_u8((s + 1) / 2), p2 = plane_u8(quarter(W, l));
        ws = most(ws, 33 * p1 + 50 * p2 + 2 * most(p1, 2 * p2) + 256);
    }
    return ws;
}
// What the layout for 8 MB, or for 4 MB the smallest of its three, takes with T workers
static uint64_t need3(uint32_t W, uint32_t H, uint64_t T, int large) {
    uint64_t w[NL], h[NL], two = 0, masks = 0;
    for (int l = 0; l < NL; l++) { w[l] = quarter(W, l); h[l] = quarter(H, l); }
    for (int l = 1; l < NL; l++) {
        const int m = l < 5 ? l : 5;
        two += 2 * pad(w[l], h[l]);
        masks += mask(w[0] >> m, h[0] >> m);
    }
    const uint64_t slot = pad(w[0], h[0]), mask0 = mask(w[0], h[0]), co0 = coarse(w[1], h[1]), co1 = coarse(w[2], h[2]), gather = take(T * GDST * 128);
    if (large) {   // two halves: level 0's three images in the first, with the rest of what its chains read if that has room
        const uint64_t page = 4 * MB, first = 3 * slot + mask0 + co0;
        const uint64_t second = two + masks + co1 + gather + T * (up128(scratch(W, w[0])) + up128(8 * 128 + 1152) + 128);
        return 3 * slot > page ? 2 * 3 * slot : page + second + (first > page ? mask0 + co0 : 0);
    }
    // all in place; or level 0's coarse fields over the other levels' masks and coarse fields; or level 0 and the others by turns
    const uint64_t shared = gather + take(T * up128(8 * 128 + 1152)), rest = masks + co1;
    const uint64_t over = 2 * slot + two + mask0 + shared + most(rest, co0), turns = shared + most(two + rest, 2 * slot + mask0 + co0);
    return over < turns ? over : turns;   // (the first takes more than the second)
}

// ---- LSFG 4: Pipe::plan in dsp/kernels/l4_pipe.h, the vector units' graph at its smallest: blocks of four rows, the menu detection's
// memory outside the VTCM. (With the matrix unit it takes more: the engine leaves that out when it has no room.)
enum { B_LEVELS = 3, ROWS = 4, WIDE = (248 + 44) * 256 };   // levels with flow B; the tables of the 23 convolutions and 4 matchings
static uint64_t stride4(uint64_t w) { return 128 + ((4 * w + 127) & ~(uint64_t)127); }   // plane_stride
static uint64_t image(uint64_t w, uint64_t rows, uint64_t planes) { return up128(rows * planes * stride4(w) + 128); }
static uint64_t ring(uint64_t w, uint64_t h, uint64_t planes, uint64_t rows) { return image(w, rows < h ? rows : h, planes); }
static uint64_t table(uint64_t w) { return (w + 63) / 64 * 640; }   // up_bytes_of_table
static uint64_t features(uint32_t W, uint32_t H, int l) {          // the rings of a level's features
    const uint64_t w1 = lsfg_npu_l4_size(W, l + 1), h1 = lsfg_npu_l4_size(H, l + 1), w2 = lsfg_npu_l4_size(W, l + 2), h2 = lsfg_npu_l4_size(H, l + 2);
    return ring(w1, h1, 2, 4 * ROWS) * (l ? 1 : 2) + ring(w1, h1, 2, 3 * ROWS + 2) + ring(w2, h1, 4, 6 * ROWS) + 2 * ring(w2, h2, 4, 3 * ROWS + 2);
}
static uint64_t need4(uint32_t W, uint32_t H, uint64_t T) {
    const int n = lsfg_npu_l4_levels(W, H);
    const uint64_t w1 = lsfg_npu_l4_size(W, 1), h1 = lsfg_npu_l4_size(H, 1), w2 = lsfg_npu_l4_size(W, 2), h2 = lsfg_npu_l4_size(H, 2),
                   w3 = lsfg_npu_l4_size(W, 3), h3 = lsfg_npu_l4_size(H, 3);
    uint64_t t = WIDE + table(w1) + up128(most(3 * stride4(w1), 8 * stride4(w2)) + 256);
    for (int l = 0; l < n; l++) {   // two frames' features, the flows A and B, the blends, a table
        const uint64_t w = lsfg_npu_l4_size(W, l + 2), h = lsfg_npu_l4_size(H, l + 2);
        t += image(w, 2 * h + 18, 4) + 2 * (l ? image(w, h, 1) : ring(w, h, 1, 4 * ROWS)) + (l < B_LEVELS ? 2 * image(w, h, 1) : 0)
           + 2 * image(w, h + (l ? 0 : 6), 1) + table(w);
    }
    t += features(W, H, 0) + (n > 1 ? features(W, H, 1) : 0);
    t += ring(w2, h1, 4, 5 * ROWS) + 3 * ring(w2, h2, 2, 3 * ROWS + 4);                      // the menu detection's
    t += 2 * (ring(w3, h2, 5, 5 * ROWS) + 4 * ring(w3, h3, 4, 3 * ROWS + 4));                // A's, forwards and backwards
    t += 2 * (ring(w3, h2, 8, 5 * ROWS) + 3 * ring(w3, h3, 4, 3 * ROWS + 4));                // B's
    t += 2 * (ring(w3, h2, 4, 5 * ROWS) + 3 * ring(w3, h3, 2, 3 * ROWS + 4));                // C's
    // a worker's own: Worker::lay
    const uint64_t wide = most(w1, 2 * w2), before = image(wide, 1, 3) + image(w1, 3, 1) + image(w2, 1, 2) + up128(2 * w1);
    const uint64_t rows = image(wide, 3, 3) + image(w1, 3, 2) + 384 + 32 * ((w2 + 31) & ~(uint64_t)31);
    return t + up128(T * (before + most(rows, 52 * 1024)));
}

// ---- both ----
static uint32_t least(uint32_t model) { return model == LSFG_NPU_MODEL_4 ? 64 : 256; }   // the service's smallest side (lsfg_npu_local.c); its largest is 4096

int lsfg_npu_vtcm_workers(uint32_t model, uint32_t w, uint32_t h, int workers, int64_t vtcm_bytes) {
    if ((model != LSFG_NPU_MODEL_3 && model != LSFG_NPU_MODEL_4) || w < least(model) || h < least(model) || w > 4096 || h > 4096) return 0;
    const uint64_t vtcm = vtcm_bytes >= (int64_t)(8 * MB) ? 8 * MB : vtcm_bytes >= (int64_t)(4 * MB) ? 4 * MB : 0;   // tf_vtcm_budget
    int T = workers > 8 ? 8 : workers;
    while (T > 0 && (model == LSFG_NPU_MODEL_4 ? need4(w, h, (uint64_t)T) : need3(w, h, (uint64_t)T, vtcm == 8 * MB)) > vtcm) T--;
    return T > 0 ? T : 0;
}

int lsfg_npu_vtcm_largest(uint32_t model, uint32_t w, uint32_t h, int workers, int64_t vtcm_bytes, uint32_t *ow, uint32_t *oh) {
    *ow = *oh = 0;
    if (workers > 8) workers = 8;
    if (!w || !h || workers < 1) return 0;
    // the smallest width of this shape whose sides are both large enough, then halving between one that fits and one that may not
    const uint64_t s = least(model), first = (s * w + h - 1) / h;
    uint64_t lo = first > s ? first : s, hi = w;
    if (lo > hi || lsfg_npu_vtcm_workers(model, (uint32_t)lo, (uint32_t)(lo * h / w), workers, vtcm_bytes) < workers) return 0;
    while (lo < hi) {
        const uint64_t mid = (lo + hi + 1) / 2;
        if (mid <= 4096 && lsfg_npu_vtcm_workers(model, (uint32_t)mid, (uint32_t)(mid * h / w), workers, vtcm_bytes) == workers) lo = mid; else hi = mid - 1;
    }
    *ow = (uint32_t)lo; *oh = (uint32_t)(lo * h / w);
    return 1;
}
