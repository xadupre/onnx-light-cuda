// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cuda_check.h"
#include "launch_geometry.h"
#include "ml_cuda_compute/types.h"
#include "offset.h"
#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace ml_cuda_compute {
namespace kernel_detail {
template <typename T> __device__ float Read(const T *x, int64_t i) {
  return static_cast<float>(x[i]);
}
template <typename T> __device__ T Write(float x) { return static_cast<T>(x); }

} // namespace kernel_detail
} // namespace ml_cuda_compute
#define DISPATCH(...)                                                                              \
  if (type == ScalarType::Float16) {                                                               \
    using T = __half;                                                                              \
    __VA_ARGS__;                                                                                   \
  } else if (type == ScalarType::BFloat16) {                                                       \
    using T = __nv_bfloat16;                                                                       \
    __VA_ARGS__;                                                                                   \
  } else {                                                                                         \
    using T = float;                                                                               \
    __VA_ARGS__;                                                                                   \
  }
