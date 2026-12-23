// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

namespace ml_cuda_compute {

/// Normalizes each row of ``x + skip + bias`` and multiplies it by ``scale``.
/// ``round_normalized`` rounds the normalized value to the input type before
/// scaling, as ONNX RMSNormalization and its Cast-based decomposition do.
void RMSNormalization(const void *x, const void *scale, const void *skip, const void *bias, void *y,
                      void *sum, float *mean, float *inv_rms, ScalarType type, int64_t rows,
                      int64_t width, float epsilon, bool round_normalized);

} // namespace ml_cuda_compute
