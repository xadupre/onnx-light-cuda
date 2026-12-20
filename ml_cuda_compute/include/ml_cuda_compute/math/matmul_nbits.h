// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

namespace ml_cuda_compute {

/// Multiplies row-major A by the transpose of symmetric quantized B using FP32
/// accumulation. Each B row has ceil(k/32) blocks of 32 codes, low bits first;
/// scales contains one value of A's type per block. n and k must be positive,
/// bits must be 2, 4 or 8, and the caller must validate all buffer sizes.
void MatMulNBits(const void *a, const uint8_t *b, const void *scales, void *y, ScalarType type,
                 int bits, int64_t rows, int64_t n, int64_t k);

} // namespace ml_cuda_compute
