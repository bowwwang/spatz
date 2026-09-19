// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#ifndef BLKTEST_H
#define BLKTEST_H

#include <stdint.h>

// Non-power-of-two indexed block load, byte-offset index mode (Spatz).
// Gather NBLK rows of L e32 elements from a TIGHT table (row r at byte r*L*4);
// pack them tight: out[b*L + j] = tbl[idx[b]*L + j]. idx[] holds row numbers;
// the kernel scales them to byte offsets (idx*L*4) before the block gather.
void blktest_vlxblk(uint32_t *out, const uint32_t *tbl, const uint16_t *idx,
                    unsigned int nblk, unsigned int L);

#endif
