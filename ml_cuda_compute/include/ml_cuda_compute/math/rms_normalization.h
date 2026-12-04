// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

namespace ml_cuda_compute {

void RMSNormalization(const void *x, const void *scale, const void *skip, const void *bias, void *y,
                      void *sum, float *mean, float *inv_rms, ScalarType type, int64_t rows,
                      int64_t width, float epsilon);

} // namespace ml_cuda_compute
