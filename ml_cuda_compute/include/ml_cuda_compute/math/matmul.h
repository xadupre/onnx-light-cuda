// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

namespace ml_cuda_compute {

void MatMul(const void *a, const void *b, void *y, ScalarType type, int m, int n, int k,
            bool transpose_b = false, int batches = 1);

} // namespace ml_cuda_compute
