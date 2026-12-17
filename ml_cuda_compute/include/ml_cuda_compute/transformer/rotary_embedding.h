// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

namespace ml_cuda_compute {

void HalfRotaryEmbedding(const void *x, const void *cos, const void *sin, void *y, ScalarType type,
                         int64_t count, int64_t width, BroadcastLayout x_layout,
                         BroadcastLayout cos_layout, BroadcastLayout sin_layout);

void RotaryEmbedding(const void *x, const void *cos, const void *sin, void *y, ScalarType type,
                     int64_t batch, int64_t sequence, int64_t heads, int64_t width,
                     int64_t rotary_dim, bool interleaved, bool heads_first);

} // namespace ml_cuda_compute
