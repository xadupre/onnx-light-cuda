// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

namespace ml_cuda_compute {

void Multiply(const void *a, const void *b, void *y, ScalarType type, int64_t count,
              BroadcastLayout a_layout, BroadcastLayout b_layout);

} // namespace ml_cuda_compute
