#pragma once

#include <ATen/Tensor.h>

// Strip-v1 (WP3): `strip` selects the [colblock][kb][warp-tile] trellis layout
// (CB = 2, tile index ((tn / CB) * tk + kb) * CB + tn % CB, tn/kb in 16-wide
// tiles). `tk` is the total number of kb tiles of the matrix (dense: packed
// rows; batched: unpacked k / 16); tk == 0 derives it from the tensors.
// Defaults keep every pre-strip caller bit-identical (canonical addressing).

void reconstruct
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K,
    bool mcg,
    bool mul1,
    bool strip = false,
    int tk = 0
);

void reconstruct_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K,
    bool mcg,
    bool mul1,
    int64_t n_offset,
    bool strip = false,
    int tk = 0
);

void reconstruct_had_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    at::Tensor suh,
    at::Tensor svh,
    float K,
    bool mcg,
    bool mul1,
    int64_t n_offset,
    bool strip = false,
    int tk = 0
);

void reconstruct_had_batch
(
    at::Tensor unpacked,
    at::Tensor packed_ptrs,
    at::Tensor suh_ptrs,
    at::Tensor svh_ptrs,
    float K,
    bool mcg,
    bool mul1,
    bool strip = false,
    int tk = 0
);

void reconstruct_batch
(
    at::Tensor unpacked,
    at::Tensor packed_ptrs,
    float K,
    bool mcg,
    bool mul1,
    bool strip = false,
    int tk = 0
);

#if !defined(USE_ROCM)
// Reconstruct rotated-basis weights directly into transposed [N_slice, K] int8 for cuBLAS INT8 GEMM.
// Returns the global dequantization scale S_w (W ≈ W_q * S_w).
float reconstruct_int8_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K,
    bool mcg,
    bool mul1,
    int64_t n_offset
);
#endif
