// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/transformer/rotary_embedding.h"

#include <type_traits>

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {
constexpr int64_t kFullHeadWidth = 128;

__device__ __half RotateHalf(__half x, __half partner, __half cosine, __half sine) {
  // Match ONNX Runtime CUDA: round the sine term before the FP16 FMA.
  return __hfma(x, cosine, __hmul_rn(partner, sine));
}

__global__ void FullRotaryHalfKernel(const __half *x, const __half *cos, const __half *sin,
                                     __half *y, int64_t pairs, int64_t sequence, int64_t heads,
                                     bool heads_first) {
  constexpr int64_t half = kFullHeadWidth / 2;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < pairs;
       i += int64_t(blockDim.x) * gridDim.x) {
    const int64_t row = i / half;
    const int64_t position =
        heads_first ? (row / (sequence * heads)) * sequence + row % sequence : row / heads;
    const int64_t cache = position * half + i % half;
    const int64_t left = row * kFullHeadWidth + i % half;
    const int64_t right = left + half;
    const __half a = x[left], b = x[right], c = cos[cache], s = sin[cache];
    y[left] = RotateHalf(a, __hneg(b), c, s);
    y[right] = RotateHalf(b, a, c, s);
  }
}

template <typename T>
__global__ void HalfRotaryKernel(const T *x, const T *cos, const T *sin, T *y, int64_t n,
                                 int64_t width, BroadcastLayout lx, BroadcastLayout lc,
                                 BroadcastLayout ls) {
  const int64_t half = width / 2;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x) {
    const int64_t index = Offset(i, lx);
    const bool left = i % width < half;
    const float rotated = left ? -Read(x, index + half) : Read(x, index - half);
    // Keep the rounding of the local function's two Mul outputs before Add.
    const T a = Write<T>(__fmul_rn(Read(x, index), Read(cos, Offset(i, lc))));
    const T b = Write<T>(__fmul_rn(rotated, Read(sin, Offset(i, ls))));
    y[i] = Write<T>(static_cast<float>(a) + static_cast<float>(b));
  }
}

template <typename T>
__global__ void RotaryKernel(const T *x, const T *cos, const T *sin, T *y, int64_t n,
                             int64_t sequence, int64_t heads, int64_t width, int64_t rotary,
                             bool interleaved, bool heads_first) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x) {
    int64_t d = i % width, row = i / width;
    if (d >= rotary) {
      y[i] = x[i];
      continue;
    }
    int64_t b = row / (sequence * heads);
    int64_t s = heads_first ? row % sequence : (row / heads) % sequence;
    int64_t half = rotary / 2;
    bool second = interleaved ? d % 2 : d >= half;
    int64_t partner = interleaved ? (second ? d - 1 : d + 1) : (second ? d - half : d + half);
    int64_t cache = (b * sequence + s) * half + (interleaved ? d / 2 : d % half);
    if constexpr (std::is_same_v<T, __half>) {
      const auto other = x[i - d + partner];
      y[i] = RotateHalf(x[i], second ? other : __hneg(other), cos[cache], sin[cache]);
    } else {
      y[i] = Write<T>(Read(x, i) * Read(cos, cache) +
                      (second ? 1.f : -1.f) * Read(x, i - d + partner) * Read(sin, cache));
    }
  }
}

} // namespace

void HalfRotaryEmbedding(const void *x, const void *cos, const void *sin, void *y, ScalarType type,
                         int64_t count, int64_t width, BroadcastLayout lx, BroadcastLayout lc,
                         BroadcastLayout ls) {
  if (!count)
    return;
  DISPATCH((HalfRotaryKernel<<<Blocks(count), kThreads>>>(
      static_cast<const T *>(x), static_cast<const T *>(cos), static_cast<const T *>(sin),
      static_cast<T *>(y), count, width, lx, lc, ls)));
  detail::Check(cudaGetLastError(), "HalfRotaryEmbedding");
}

void RotaryEmbedding(const void *x, const void *cos, const void *sin, void *y, ScalarType type,
                     int64_t batch, int64_t sequence, int64_t heads, int64_t width, int64_t rotary,
                     bool interleaved, bool heads_first) {
  int64_t n = batch * sequence * heads * width;
  if (!n)
    return;
  if (type == ScalarType::Float16 && width == kFullHeadWidth && rotary == width && !interleaved) {
    FullRotaryHalfKernel<<<Blocks(n / 2), kThreads>>>(
        static_cast<const __half *>(x), static_cast<const __half *>(cos),
        static_cast<const __half *>(sin), static_cast<__half *>(y), n / 2, sequence, heads,
        heads_first);
  } else {
    DISPATCH((RotaryKernel<<<Blocks(n), kThreads>>>(
        static_cast<const T *>(x), static_cast<const T *>(cos), static_cast<const T *>(sin),
        static_cast<T *>(y), n, sequence, heads, width, rotary, interleaved, heads_first)));
  }
  detail::Check(cudaGetLastError(), "RotaryEmbedding");
}

} // namespace ml_cuda_compute
