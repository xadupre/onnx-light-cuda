// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/math/decoder_math.h"
#include <cmath>

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {
template <typename T> __global__ void UnaryKernel(const T *x, T *y, int64_t count, UnaryOp op) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(blockDim.x) * gridDim.x) {
    float v = Read(x, i);
    switch (op) {
    case UnaryOp::Sqrt:
      v = sqrtf(v);
      break;
    case UnaryOp::Cos:
      v = cosf(v);
      break;
    case UnaryOp::Sin:
      v = sinf(v);
      break;
    case UnaryOp::Neg:
      v = -v;
      break;
    }
    y[i] = Write<T>(v);
  }
}

template <bool Max> __device__ void ReduceBlock(float *partial, float value) {
  const int lane = threadIdx.x;
  partial[lane] = value;
  __syncthreads();
  for (int stride = kThreads / 2; stride; stride /= 2) {
    if (lane < stride) {
      if constexpr (Max)
        partial[lane] = fmaxf(partial[lane], partial[lane + stride]);
      else
        partial[lane] += partial[lane + stride];
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void SoftmaxKernel(const T *x, T *y, int64_t rows, int64_t width, int64_t inner) {
  __shared__ float partial[kThreads];
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t base = row / inner * width * inner + row % inner;
    float m = -INFINITY;
    for (int64_t d = threadIdx.x; d < width; d += blockDim.x)
      m = fmaxf(m, Read(x, base + d * inner));
    ReduceBlock<true>(partial, m);
    const float maximum = partial[0];
    __syncthreads();
    float sum = 0.f;
    for (int64_t d = threadIdx.x; d < width; d += blockDim.x)
      sum += expf(Read(x, base + d * inner) - maximum);
    ReduceBlock<false>(partial, sum);
    const float denominator = partial[0];
    for (int64_t d = threadIdx.x; d < width; d += blockDim.x) {
      const int64_t i = base + d * inner;
      y[i] = Write<T>(expf(Read(x, i) - maximum) / denominator);
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void MeanKernel(const T *x, T *y, int64_t rows, int64_t width, BroadcastLayout kept,
                           BroadcastLayout reduced) {
  __shared__ float partial[kThreads];
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t base = Offset(row, kept);
    float sum = 0.f;
    for (int64_t d = threadIdx.x; d < width; d += blockDim.x)
      sum += Read(x, base + Offset(d, reduced));
    ReduceBlock<false>(partial, sum);
    if (threadIdx.x == 0)
      y[row] = Write<T>(width ? partial[0] / static_cast<float>(width) : NAN);
    __syncthreads();
  }
}
} // namespace

void Unary(const void *x, void *y, ScalarType type, int64_t count, UnaryOp op) {
  if (!count)
    return;
  DISPATCH((UnaryKernel<<<Blocks(count), kThreads>>>(static_cast<const T *>(x), static_cast<T *>(y),
                                                     count, op)));
  detail::Check(cudaGetLastError(), "Unary");
}

void Softmax(const void *x, void *y, ScalarType type, int64_t outer, int64_t width, int64_t inner) {
  if (!outer || !width || !inner)
    return;
  const int64_t rows = outer * inner;
  DISPATCH((SoftmaxKernel<<<std::min<int64_t>(rows, 4096), kThreads>>>(
      static_cast<const T *>(x), static_cast<T *>(y), rows, width, inner)));
  detail::Check(cudaGetLastError(), "Softmax");
}

void ReduceMean(const void *x, void *y, ScalarType type, int64_t rows, int64_t width,
                BroadcastLayout kept, BroadcastLayout reduced) {
  if (!rows)
    return;
  DISPATCH((MeanKernel<<<std::min<int64_t>(rows, 4096), kThreads>>>(
      static_cast<const T *>(x), static_cast<T *>(y), rows, width, kept, reduced)));
  detail::Check(cudaGetLastError(), "ReduceMean");
}
} // namespace ml_cuda_compute
