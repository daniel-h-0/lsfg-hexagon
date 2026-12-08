// SPDX-License-Identifier: GPL-3.0-or-later
// DSP-side implementation of thorflow.idl (the skel calls these). One tf_session per open handle.
#include "AEEStdErr.h"
#include "HAP_mem.h"
#include "thorflow.h"
#include "tf_engine.h"
#include "tf_flow.h"
#include "tf_session.h"

namespace {

tf_session* S(remote_handle64 h) {
  tf_session* s = (tf_session*)(uintptr_t)h;
  return (s && s->magic == TF_SESSION_MAGIC) ? s : nullptr;
}

uint64_t checksum(const uint8_t* p, uint32_t n) {
  uint64_t s = 0;
  const uint32_t* w = (const uint32_t*)p;
  for (uint32_t i = 0; i < n / 4; i++) s += (uint64_t)w[i] * (i % 251 + 1);
  return s;
}

}  // namespace

extern "C" {

int thorflow_open(const char* uri, remote_handle64* h) {
  (void)uri;
  tf_session* s = (tf_session*)tf_alloc(sizeof(tf_session));
  if (!s) return AEE_ENOMEMORY;
  s->magic = TF_SESSION_MAGIC;
  for (int i = 0; i < TF_FD_SLOTS; i++) s->fds[i].fd = -1;
  *h = (remote_handle64)(uintptr_t)s;
  return 0;
}

int thorflow_close(remote_handle64 h) {
  tf_session* s = S(h);
  if (!s) return AEE_EBADPARM;
  if (s->eng) { tf_engine_close(s->eng); s->eng = nullptr; }
  tf_vtcm_release(&s->vtcm);
  for (int i = 0; i < TF_FD_SLOTS; i++) if (s->fds[i].fd >= 0) HAP_mmap_put(s->fds[i].fd);
  if (s->power_mode) tf_power(s, 0, nullptr);
  s->magic = 0;
  free(s);
  return 0;
}

int thorflow_ping(remote_handle64 h, int x, int* y) {
  (void)h;
  *y = x + 1;
  return 0;
}

int thorflow_bufs(remote_handle64 h, const unsigned char* a, int aLen, unsigned char* b, int bLen, int touch, int64* res,
                  int resLen) {
  (void)h;
  if (resLen < 2) return AEE_EBADPARM;
  const uint64_t t0 = tf_ticks();
  uint64_t sum = 0;
  if (touch == 1) {
    for (int i = 0; i < aLen; i += 4096) sum += a[i];
    for (int i = 0; i < bLen; i += 4096) b[i] = (unsigned char)i;
  } else if (touch == 2) {
    sum = checksum(a, (uint32_t)aLen);
    const int n = aLen < bLen ? aLen : bLen;
    for (int i = 0; i < n; i++) b[i] = a[i] ^ 0x5a;
  }
  res[0] = (int64)sum;
  res[1] = (int64)(tf_ticks() - t0);
  return 0;
}

int thorflow_fdop(remote_handle64 h, int op, int slot, int fd, int len, int arg, int64* res, int resLen) {
  tf_session* s = S(h);
  if (!s || slot < 0 || slot >= TF_FD_SLOTS || resLen < 4) return AEE_EBADPARM;
  tf_fdslot& f = s->fds[slot];
  const uint64_t t0 = tf_ticks();
  int rc = 0;
  res[0] = res[1] = res[2] = res[3] = 0;
  switch (op) {
    case 0: {  // map
      if (f.fd >= 0) return TF_ERR_STATE;
      void* va = nullptr;
      uint64 pa = 0;
      rc = HAP_mmap_get(fd, &va, &pa);
      if (rc) return rc;
      f.fd = fd; f.va = va; f.len = (uint32_t)len;
      res[1] = (int64)(uintptr_t)va;
      res[2] = ((uintptr_t)va & 127) == 0;
      break;
    }
    case 1:  // unmap
      if (f.fd < 0) return TF_ERR_STATE;
      rc = HAP_mmap_put(f.fd);
      f.fd = -1; f.va = nullptr; f.len = 0;
      break;
    case 2: {  // checksum, optionally after a cache invalidate
      if (f.fd < 0) return TF_ERR_STATE;
      const uint64_t c0 = tf_ticks();
      if (arg & 1) tf_cache_invalidate(f.va, f.len);
      res[2] = (int64)(tf_ticks() - c0);
      res[1] = (int64)checksum((const uint8_t*)f.va, f.len);
      break;
    }
    case 3: {  // fill, then flush unless arg & 0x100
      if (f.fd < 0) return TF_ERR_STATE;
      uint8_t* p = (uint8_t*)f.va;
      for (uint32_t i = 0; i < f.len; i += 4) *(uint32_t*)(p + i) = (i + (uint32_t)(arg & 0xff)) * 2654435761u;
      const uint64_t c0 = tf_ticks();
      if (!(arg & 0x100)) tf_cache_flush(f.va, f.len);
      res[2] = (int64)(tf_ticks() - c0);
      res[1] = (int64)checksum(p, f.len);
      break;
    }
    default:
      return AEE_EBADPARM;
  }
  res[0] = (int64)(tf_ticks() - t0);
  return rc;
}

int thorflow_bench(remote_handle64 h, int id, const int* args, int argsLen, int64* res, int resLen) {
  tf_session* s = S(h);
  if (!s) return AEE_EBADPARM;
  return tf_bench_run(s, id, args, argsLen, (int64_t*)res, resLen);
}

int thorflow_eopen(remote_handle64 h, const int* cfg, int cfgLen, const unsigned char* blob, int blobLen, int64* info,
                   int infoLen) {
  tf_session* s = S(h);
  if (!s) return AEE_EBADPARM;
  if (s->eng) return TF_ERR_STATE;
  return tf_engine_open(&s->eng, cfg, cfgLen, blob, blobLen, (int64_t*)info, infoLen);
}

int thorflow_erun(remote_handle64 h, const unsigned char* inp, int inpLen, unsigned char* outp, int outpLen, int64* stats,
                  int statsLen) {
  tf_session* s = S(h);
  if (!s || !s->eng) return AEE_EBADPARM;
  return tf_engine_run(s->eng, inp, inpLen, outp, outpLen, (int64_t*)stats, statsLen);
}

int thorflow_erun_fd(remote_handle64 h, int in_slot, int out_slot, int64* stats, int statsLen) {
  tf_session* s = S(h);
  if (!s || !s->eng || in_slot < 0 || in_slot >= TF_FD_SLOTS || out_slot < 0 || out_slot >= TF_FD_SLOTS) return AEE_EBADPARM;
  tf_fdslot& fi = s->fds[in_slot];
  tf_fdslot& fo = s->fds[out_slot];
  if (fi.fd < 0 || fo.fd < 0 || statsLen < TFE_ST_N) return TF_ERR_STATE;
  // The fd mappings get no cache maintenance from the driver: drop stale input lines before reading, write the
  // output back after writing.
  const uint64_t c0 = tf_ticks();
  tf_cache_invalidate(fi.va, fi.len);
  const uint64_t c1 = tf_ticks();
  int rc = tf_engine_run(s->eng, (const uint8_t*)fi.va, (int)fi.len, (uint8_t*)fo.va, (int)fo.len, (int64_t*)stats, statsLen);
  const uint64_t c2 = tf_ticks();
  tf_cache_flush(fo.va, fo.len);
  const uint64_t c3 = tf_ticks();
  stats[TFE_ST_CACHE_TICKS] = (int64)((c1 - c0) + (c3 - c2));
  return rc;
}

int thorflow_frun(remote_handle64 h, const unsigned char* inp, int inpLen, unsigned char* outp, int outpLen, const int* offs,
                  int offsLen, int part, int64* stats, int statsLen) {
  tf_session* s = S(h);
  if (!s || !s->eng || !s->eng->flow) return AEE_EBADPARM;
  if (s->eng->cfg[TFE_CFG_PIPELINE] == TFE_PIPE_FRAME)   // one game frame; part = TFR_* flags
    return tf_flow_run_frame(s->eng->flow, s->eng, inp, inpLen, outp, outpLen, offs, offsLen, part, (int64_t*)stats, statsLen);
  return tf_flow_run(s->eng->flow, s->eng, inp, inpLen, outp, outpLen, offs, offsLen, part, (int64_t*)stats, statsLen);
}

int thorflow_eclose(remote_handle64 h) {
  tf_session* s = S(h);
  if (!s) return AEE_EBADPARM;
  if (s->eng) { tf_engine_close(s->eng); s->eng = nullptr; }
  return 0;
}

}  // extern "C"
