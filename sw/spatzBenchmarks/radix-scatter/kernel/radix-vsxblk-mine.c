// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

// radix-scatter, VSXBLK arm — YOUR implementation.
//
// Same interface header and same generated data as the reference arm
// (kernel/radix-vsxblk.c), so the two build as separate targets and can be
// compared cycle-for-cycle on identical inputs:
//   reference:  test-spatzBenchmarks-radix-scatter-vsxblk-{n8192,n65536}
//   this arm:   test-spatzBenchmarks-radix-scatter-vsxblk-mine-{n8192,n65536}
//
// Contract (from the generator + reference):
//   - dst, src are uint32_t*; slot is uint16_t*; n = record count (rs_l.NREC).
//   - 16-B records = RD = 4 e32 words each; record r lives at src[r*4 .. r*4+3]
//     and must land at dst[slot[r]*4 .. slot[r]*4+3].
//   - slot[] is a permutation (each destination slot written exactly once).
//   - Correctness check (main): dst[slot[r]*4 + d] == src[r*4 + d].
//
// vsxblk notes (see SKILL_spatz-kernel-writing.md):
//   - vsetblklen sets elements-per-record (= 4 here); one vsxblkei16.v then
//     scatters a whole e32 group, record i -> dst + slot[i] * (blk_len*4 B).
//   - one instruction per asm volatile; every vector access >= 32 B (all 4
//     VLSU ports); no #if / macro instruction variants.

#include "radix-vsxblk.h"

void scatter_vsxblk(uint32_t *dst, const uint32_t *src, const uint16_t *slot,
                    const unsigned int n) {
  const unsigned int rd = 4;        // e32 elements per record (16-B records)
  const unsigned int chunk = 32;    // records per chunk
  const unsigned int pay_el = 128;  // 128 32-bit ele -> 8x512 for the full VLMAX
  const uint16_t *si = slot;
  const uint32_t *pi = src;

  asm volatile("vsetblklen %0" ::"r"(rd));

  // prologue: chunk 0 -> A
  asm volatile("vsetvli zero, %0, e16, m1, ta, ma" ::"r"(chunk));
  asm volatile("vle16.v v2, (%0)" ::"r"(si) : "memory");
  asm volatile("vsetvli zero, %0, e32, m8, ta, ma" ::"r"(pay_el));
  asm volatile("vle32.v v8, (%0)"  ::"r"(pi) : "memory");
  for (unsigned int r = 1; r < n; r += chunk) {

    asm volatile("vsxblkei16.v v8, (%0), v2" ::"r"(dst) : "memory");
    asm volatile("vsetvli zero, %0, e16, m1, ta, ma" ::"r"(chunk));
    asm volatile("vle16.v v2, (%0)" ::"r"(si + chunk) : "memory");
    asm volatile("vsetvli zero, %0, e32, m8, ta, ma" ::"r"(pay_el));
    asm volatile("vle32.v v8, (%0)" ::"r"(pi + pay_el) : "memory");
    si += chunk;
    pi += pay_el;
  }
}
