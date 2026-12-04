// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cuda_check.h"
#include "ml_cuda_compute/types.h"
#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace ml_cuda_compute {
namespace kernel_detail {
constexpr int kThreads = 256;
inline int Blocks(int64_t n) { return static_cast<int>(std::min<int64_t>((n + 255) / 256, 4096)); }

__device__ inline int64_t Offset(int64_t i, const BroadcastLayout &layout) {
  int64_t offset = 0;
  for (int d = layout.rank - 1; d >= 0; --d) {
    offset += (i % layout.dims[d]) * layout.strides[d];
    i /= layout.dims[d];
  }
  return offset;
}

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
