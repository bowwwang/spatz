// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

// Non-power-of-two indexed block load on Spatz, byte-offset index mode.
//
// ISA (Phase-0 spec, to be implemented in Phases 1-3):
//   vsetblklen rs1   -- rs1[15:0] = logical block length L (elements);
//                       rs1[31]   = byte-offset index mode (1 = index vs2 is a
//                       byte offset added directly to rs1; 0 = block-number
//                       mode, the shipped power-of-two behaviour). The block
//                       length may be any value 1..512 in byte-offset mode.
//   vlxblkei16.v vd,(rs1),vs2  -- gather NBLK blocks of L elements; vl = NBLK*L
//                       (packed destination). In byte-offset mode the addressing
//                       is base = rs1 + vs2[b] (no scaling), and blocks pack
//                       tight in vd. Requires L*ELE a multiple of 8 B (one
//                       memory port) in the first cut.
//
// Until the RTL implements the mode, this kernel documents the intended
// sequence; it is the golden vehicle for the directed check in main.

#include "blktest.h"

#define BLK_BYTEOFF_MODE (1u << 31)

void blktest_vlxblk(uint32_t *out, const uint32_t *tbl, const uint16_t *idx,
                    unsigned int nblk, unsigned int L) {
  const unsigned int ele = 4;               // e32
#ifdef BLK_POW2
  // Diagnostic: ORIGINAL power-of-two block-NUMBER mode (byteoff = 0). The index
  // is the block/row NUMBER and the hardware scales it by the (power-of-two)
  // block size. Same tight table and expected result; used to isolate whether a
  // vl>128 cap is pre-existing (e32 m8) or specific to the byte-offset path.
  asm volatile("vsetblklen %0" ::"r"(L));
  asm volatile("vsetvli zero, %0, e16, m1, ta, ma" ::"r"(nblk));
  asm volatile("vle16.v v2, (%0)" ::"r"(idx) : "memory");
  asm volatile("vsetvli zero, %0, e32, m8, ta, ma" ::"r"(nblk * L));
  asm volatile("vlxblkei16.v v8, (%0), v2" ::"r"(tbl) : "memory");
  asm volatile("vse32.v v8, (%0)" ::"r"(out) : "memory");
#else
  // Configure: logical length L, byte-offset index mode.
  asm volatile("vsetblklen %0" ::"r"(L | BLK_BYTEOFF_MODE));

  // Load row numbers (u16) and scale to byte offsets: off[b] = idx[b] * L * 4.
  asm volatile("vsetvli zero, %0, e16, m1, ta, ma" ::"r"(nblk));
  asm volatile("vle16.v v2, (%0)" ::"r"(idx) : "memory");
  asm volatile("vmul.vx v2, v2, %0" ::"r"(L * ele));

  // Gather: e32 data, e16 byte-offset index; vl = NBLK*L packed elements.
  asm volatile("vsetvli zero, %0, e32, m8, ta, ma" ::"r"(nblk * L));
  asm volatile("vlxblkei16.v v8, (%0), v2" ::"r"(tbl) : "memory");

  // Store the packed result.
  asm volatile("vse32.v v8, (%0)" ::"r"(out) : "memory");
#endif
}
