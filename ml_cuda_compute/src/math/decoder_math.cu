// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/math/decoder_math.h"
#include <cmath>

#if __has_include(<cub/block/block_reduce.cuh>)
#include <cub/block/block_reduce.cuh>
#endif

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

// The block result is only valid on thread zero.
#if __has_include(<cub/block/block_reduce.cuh>)
using BlockReduce = cub::BlockReduce<float, kThreads>;
using ReductionStorage = BlockReduce::TempStorage;

struct Maximum {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

template <bool Max> __device__ float ReduceBlock(ReductionStorage &storage, float value) {
  if constexpr (Max)
    return BlockReduce(storage).Reduce(value, Maximum{});
  else
    return BlockReduce(storage).Sum(value);
}
#else
// cuda4cpu does not provide CUB.
using ReductionStorage = float[kThreads];

template <bool Max> __device__ float ReduceBlock(ReductionStorage &partial, float value) {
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
  return lane == 0 ? partial[0] : value;
}
#endif

template <typename T>
__global__ void SoftmaxKernel(const T *x, T *y, int64_t rows, int64_t width, int64_t inner) {
  __shared__ ReductionStorage storage;
  __shared__ float maximum, denominator;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t base = row / inner * width * inner + row % inner;
    float m = -INFINITY;
    for (int64_t d = threadIdx.x; d < width; d += blockDim.x)
      m = fmaxf(m, Read(x, base + d * inner));
    m = ReduceBlock<true>(storage, m);
    if (threadIdx.x == 0)
      maximum = m;
    __syncthreads();
    float sum = 0.f;
    for (int64_t d = threadIdx.x; d < width; d += blockDim.x)
      sum += expf(Read(x, base + d * inner) - maximum);
    sum = ReduceBlock<false>(storage, sum);
    if (threadIdx.x == 0)
      denominator = sum;
    __syncthreads();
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
  __shared__ ReductionStorage storage;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t base = Offset(row, kept);
    float sum = 0.f;
    for (int64_t d = threadIdx.x; d < width; d += blockDim.x)
      sum += Read(x, base + Offset(d, reduced));
    sum = ReduceBlock<false>(storage, sum);
    if (threadIdx.x == 0)
      y[row] = Write<T>(width ? sum / static_cast<float>(width) : NAN);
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
