// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/math/rms_normalization.h"

#include <type_traits>

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {
template <typename T>
__device__ float ResidualValue(const T *x, const T *skip, const T *bias, int64_t i, int64_t d) {
  float value = Read(x, i);
  if constexpr (!std::is_same_v<T, float>) {
    if (skip) {
      // Form the residual in the input dtype before accumulating in FP32.
      if (bias)
        value = static_cast<float>(Write<T>(value + Read(bias, d)));
      return static_cast<float>(Write<T>(value + Read(skip, i)));
    }
  }
  if (skip)
    value += Read(skip, i);
  if (bias)
    value += Read(bias, d);
  return value;
}

template <typename T>
__global__ void RMSKernel(const T *x, const T *scale, const T *skip, const T *bias, T *y, T *sum,
                          float *mean, float *inv_rms, int64_t rows, int64_t width, float epsilon,
                          bool round_normalized) {
  __shared__ float partial[kThreads];
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    float total = 0;
    for (int64_t d = threadIdx.x; d < width; d += blockDim.x) {
      int64_t i = row * width + d;
      float value = ResidualValue(x, skip, bias, i, d);
      if (sum)
        sum[i] = Write<T>(value);
      total += value * value;
    }
    partial[threadIdx.x] = total;
    __syncthreads();
    for (int s = kThreads / 2; s; s /= 2) {
      if (threadIdx.x < s)
        partial[threadIdx.x] += partial[threadIdx.x + s];
      __syncthreads();
    }
    float inv = rsqrtf(partial[0] / width + epsilon);
    if (mean && threadIdx.x == 0)
      mean[row] = 0.f;
    if (inv_rms && threadIdx.x == 0)
      inv_rms[row] = inv;
    for (int64_t d = threadIdx.x; d < width; d += blockDim.x) {
      int64_t i = row * width + d;
      float normalized = ResidualValue(x, skip, bias, i, d) * inv;
      // ONNX RMSNormalization casts the normalized value back before scaling.
      if (round_normalized)
        normalized = static_cast<float>(Write<T>(normalized));
      y[i] = Write<T>(normalized * Read(scale, d));
    }
    __syncthreads();
  }
}

} // namespace

void RMSNormalization(const void *x, const void *scale, const void *skip, const void *bias, void *y,
                      void *sum, float *mean, float *inv_rms, ScalarType type, int64_t rows,
                      int64_t width, float epsilon, bool round_normalized) {
  if (!rows)
    return;
  DISPATCH((RMSKernel<<<static_cast<int>(std::min<int64_t>(rows, 4096)), kThreads>>>(
      static_cast<const T *>(x), static_cast<const T *>(scale), static_cast<const T *>(skip),
      static_cast<const T *>(bias), static_cast<T *>(y), static_cast<T *>(sum), mean, inv_rms, rows,
      width, epsilon, round_normalized)));
  detail::Check(cudaGetLastError(), "RMSNormalization");
}

} // namespace ml_cuda_compute
