// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/math/abs.h"
#include "ml_cuda_compute/math/abs_op.h"

#include "cuda_check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ml_cuda_compute {
namespace {

constexpr unsigned int kThreadsPerBlock = 256;
// Grid-stride loops cover larger inputs; this bounds the launch size.
constexpr std::size_t kMaxBlocks = 4096;

template <typename T> __global__ void AbsKernel(const T *x, T *y, std::size_t n) {
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    y[i] = AbsValue(x[i]);
  }
}

template <typename T> void Launch(const T *x, T *y, std::size_t n, Stream stream) {
  if (n == 0) {
    return;
  }
  const std::size_t blocks = std::min((n + kThreadsPerBlock - 1) / kThreadsPerBlock, kMaxBlocks);
  AbsKernel<T><<<static_cast<unsigned int>(blocks), kThreadsPerBlock, 0,
                 static_cast<cudaStream_t>(stream)>>>(x, y, n);
  detail::Check(cudaGetLastError(), "launch Abs");
}

} // namespace

void AbsFloat32(const float *x, float *y, std::size_t n, Stream stream) { Launch(x, y, n, stream); }
void AbsFloat64(const double *x, double *y, std::size_t n, Stream stream) {
  Launch(x, y, n, stream);
}
void AbsFloat16Bits(const std::uint16_t *x, std::uint16_t *y, std::size_t n, Stream stream) {
  Launch(x, y, n, stream);
}
void AbsInt8(const std::int8_t *x, std::int8_t *y, std::size_t n, Stream stream) {
  Launch(x, y, n, stream);
}
void AbsInt16(const std::int16_t *x, std::int16_t *y, std::size_t n, Stream stream) {
  Launch(x, y, n, stream);
}
void AbsInt32(const std::int32_t *x, std::int32_t *y, std::size_t n, Stream stream) {
  Launch(x, y, n, stream);
}
void AbsInt64(const std::int64_t *x, std::int64_t *y, std::size_t n, Stream stream) {
  Launch(x, y, n, stream);
}

} // namespace ml_cuda_compute
