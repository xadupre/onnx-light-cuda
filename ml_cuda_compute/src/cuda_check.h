// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>

namespace ml_cuda_compute::detail {

inline void Check(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("ml_cuda_compute: ") + operation +
                             " failed: " + cudaGetErrorString(status));
  }
}

} // namespace ml_cuda_compute::detail
