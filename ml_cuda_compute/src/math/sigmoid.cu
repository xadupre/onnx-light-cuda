// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/math/sigmoid.h"

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {
template <typename T> __global__ void SigmoidKernel(const T *x, T *y, int64_t n) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x)
    y[i] = Write<T>(1.0f / (1.0f + expf(-Read(x, i))));
}

} // namespace

void Sigmoid(const void *x, void *y, ScalarType type, int64_t count) {
  if (!count)
    return;
  DISPATCH((SigmoidKernel<<<Blocks(count), kThreads>>>(static_cast<const T *>(x),
                                                       static_cast<T *>(y), count)));
  detail::Check(cudaGetLastError(), "Sigmoid");
}

} // namespace ml_cuda_compute
