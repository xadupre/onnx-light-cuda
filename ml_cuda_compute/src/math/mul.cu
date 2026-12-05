// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/math/mul.h"

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {
template <typename T>
__global__ void MultiplyKernel(const T *a, const T *b, T *y, int64_t n, BroadcastLayout la,
                               BroadcastLayout lb) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x)
    y[i] = Write<T>(Read(a, Offset(i, la)) * Read(b, Offset(i, lb)));
}

} // namespace

void Multiply(const void *a, const void *b, void *y, ScalarType type, int64_t count,
              BroadcastLayout la, BroadcastLayout lb) {
  if (!count)
    return;
  DISPATCH((MultiplyKernel<<<Blocks(count), kThreads>>>(
      static_cast<const T *>(a), static_cast<const T *>(b), static_cast<T *>(y), count, la, lb)));
  detail::Check(cudaGetLastError(), "Mul");
}

} // namespace ml_cuda_compute
