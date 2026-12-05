// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace ml_cuda_compute {

enum class ScalarType { Float16, Float32, BFloat16 };

// Inline layouts keep launch metadata independent of both CUDA and onnx-light.
struct BroadcastLayout {
  int rank = 0;
  int64_t dims[16]{};
  int64_t strides[16]{};
};

} // namespace ml_cuda_compute
