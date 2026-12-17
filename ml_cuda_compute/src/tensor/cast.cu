// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/tensor/cast.h"

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {
__global__ void CastKernel(const int64_t *x, bool *y, int64_t n) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x)
    y[i] = x[i] != 0;
}

template <typename From, typename To>
__global__ void CastFloatKernel(const From *x, To *y, int64_t n) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x)
    y[i] = Write<To>(Read(x, i));
}

template <typename From> void CastTo(const void *x, void *y, ScalarType to, int64_t count) {
  const From *input = static_cast<const From *>(x);
  switch (to) {
  case ScalarType::Float16:
    CastFloatKernel<<<Blocks(count), kThreads>>>(input, static_cast<__half *>(y), count);
    break;
  case ScalarType::BFloat16:
    CastFloatKernel<<<Blocks(count), kThreads>>>(input, static_cast<__nv_bfloat16 *>(y), count);
    break;
  case ScalarType::Float32:
    CastFloatKernel<<<Blocks(count), kThreads>>>(input, static_cast<float *>(y), count);
    break;
  }
}

} // namespace

void CastInt64ToBool(const int64_t *x, bool *y, int64_t count) {
  if (!count)
    return;
  CastKernel<<<Blocks(count), kThreads>>>(x, y, count);
  detail::Check(cudaGetLastError(), "Cast");
}

void CastFloat(const void *x, void *y, ScalarType type, ScalarType to, int64_t count) {
  if (!count)
    return;
  DISPATCH((CastTo<T>(x, y, to, count)));
  detail::Check(cudaGetLastError(), "Cast floating point");
}

void CastInt64ToFloat(const int64_t *x, void *y, ScalarType to, int64_t count) {
  if (!count)
    return;
  CastTo<int64_t>(x, y, to, count);
  detail::Check(cudaGetLastError(), "Cast INT64 to floating point");
}

} // namespace ml_cuda_compute
