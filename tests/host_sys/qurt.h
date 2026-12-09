// SPDX-License-Identifier: GPL-3.0-or-later
// dsp/sys/qurt.h for a build of the DSP's own sources on a 64-bit host (tests/test_fd_cache.cpp): an address that
// fits 32 bits on the DSP takes 64 here. Everything else is dsp/sys/qurt.h's.
#pragma once
#include <stddef.h>
#include <stdint.h>
#define qurt_addr_t qurt_addr32_t
#define qurt_size_t qurt_size32_t
#define qurt_mem_cache_clean qurt_mem_cache_clean32
#include_next <qurt.h>
#undef qurt_addr_t
#undef qurt_size_t
#undef qurt_mem_cache_clean
typedef uintptr_t qurt_addr_t;
typedef size_t qurt_size_t;
#ifdef __cplusplus
extern "C"
#endif
int qurt_mem_cache_clean(qurt_addr_t addr, qurt_size_t size, qurt_mem_cache_op_t op, qurt_mem_cache_type_t type);
