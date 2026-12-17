// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

namespace ml_cuda_compute {
enum class UnaryOp { Sqrt, Cos, Sin, Neg };

void Unary(const void *x, void *y, ScalarType type, int64_t count, UnaryOp op);
void Softmax(const void *x, void *y, ScalarType type, int64_t outer, int64_t width, int64_t inner);
void ReduceMean(const void *x, void *y, ScalarType type, int64_t rows, int64_t width,
                BroadcastLayout kept, BroadcastLayout reduced);
} // namespace ml_cuda_compute
