// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

namespace ml_cuda_compute {

void CastInt64ToBool(const int64_t *x, bool *y, int64_t count);
void CastInt64ToFloat(const int64_t *x, void *y, ScalarType to, int64_t count);
void CastFloat(const void *x, void *y, ScalarType type, ScalarType to, int64_t count);

} // namespace ml_cuda_compute
