// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

namespace ml_cuda_compute {

void Sigmoid(const void *x, void *y, ScalarType type, int64_t count);

} // namespace ml_cuda_compute
