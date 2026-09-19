// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

// blktest (Spatz): directed correctness test for non-power-of-two indexed block
// load (byte-offset mode). Unlike the perf benchmarks this KEEPS its check -
// correctness of the new mechanism is the whole point, and the check is a small
// NBLK*L integer compare.

#include <benchmark.h>
#include <snrt.h>
#include <stdio.h>

#include DATAHEADER
#include "kernel/blktest.c"

int main() {
  const unsigned int cid = snrt_cluster_core_idx();

#if USE_CACHE == 1
  uint32_t spm_size = 16;
#else
  uint32_t spm_size = 120;
#endif
  if (cid == 0)
    l1d_init(spm_size);
  snrt_cluster_hw_barrier();

  int error = 0;
  if (cid == 0) {
    unsigned int t = benchmark_get_cycle();
    blktest_vlxblk(bt_out, bt_tbl, bt_idx, bt_l.NBLK, bt_l.L);
    asm volatile("fence" ::: "memory");
    t = benchmark_get_cycle() - t;

    unsigned int fails = 0;
    for (unsigned int i = 0; i < bt_l.NBLK * bt_l.L; ++i)
      if (bt_out[i] != bt_exp[i]) {
        if (fails < 12)
          printf("FAILED i=%u (blk=%u j=%u): got 0x%x exp 0x%x\n", i,
                 i / bt_l.L, i % bt_l.L, bt_out[i], bt_exp[i]);
        fails++;
      }
#ifdef PRINT_RESULT
    printf("blktest L=%u NBLK=%u NROWS=%u: took %u cycles %s (%u/%u wrong)\n",
           bt_l.L, bt_l.NBLK, bt_l.NROWS, t, fails ? "CHECK-FAILED" : "CHECK-OK",
           fails, bt_l.NBLK * bt_l.L);
#endif
    error = fails > 255 ? 255 : (int)fails;
  }

  snrt_cluster_hw_barrier();
  set_eoc();
  return error;
}
