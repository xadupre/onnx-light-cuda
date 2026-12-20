// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/math/matmul_nbits.h"

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {

constexpr int kBlockSize = 32;
constexpr int kOutputsPerBlock = kThreads / kBlockSize;

template <typename T, int Bits>
__global__ void MatMulNBitsKernel(const T *a, const uint8_t *b, const T *scales, T *y,
                                  int64_t count, int64_t n, int64_t k) {
  constexpr int codes_per_byte = 8 / Bits;
  constexpr int mask = (1 << Bits) - 1;
  constexpr int zero = 1 << (Bits - 1);
  const int lane = threadIdx.x % kBlockSize;
  const int64_t blocks = 1 + (k - 1) / kBlockSize;
  const int64_t bytes_per_column = blocks * (kBlockSize / codes_per_byte);
  // Each warp computes one output, reading consecutive codes from a packed B column.
  for (int64_t i = int64_t(blockIdx.x) * kOutputsPerBlock + threadIdx.x / kBlockSize; i < count;
       i += int64_t(gridDim.x) * kOutputsPerBlock) {
    const T *row = a + (i / n) * k;
    const auto column = i % n;
    const uint8_t *packed = b + column * bytes_per_column;
    const T *scale = scales + column * blocks;
    float sum = 0.f;
    for (int64_t d = lane; d < k; d += kBlockSize) {
      const int code = (packed[d / codes_per_byte] >> (Bits * (d % codes_per_byte))) & mask;
      const float weight = (code - zero) * Read(scale, d / kBlockSize);
      sum = fmaf(Read(row, d), weight, sum);
    }
    for (int offset = kBlockSize / 2; offset; offset /= 2)
      sum += __shfl_xor_sync(0xffffffff, sum, offset);
    if (lane == 0)
      y[i] = Write<T>(sum);
  }
}

template <typename T>
void Launch(const T *a, const uint8_t *b, const T *scales, T *y, int bits, int64_t count, int64_t n,
            int64_t k) {
  const auto grid = static_cast<int>(std::min<int64_t>(1 + (count - 1) / kOutputsPerBlock, 4096));
  switch (bits) {
  case 2:
    MatMulNBitsKernel<T, 2><<<grid, kThreads>>>(a, b, scales, y, count, n, k);
    break;
  case 4:
    MatMulNBitsKernel<T, 4><<<grid, kThreads>>>(a, b, scales, y, count, n, k);
    break;
  case 8:
    MatMulNBitsKernel<T, 8><<<grid, kThreads>>>(a, b, scales, y, count, n, k);
    break;
  default:
    throw std::invalid_argument("MatMulNBits requires bits=2, 4 or 8.");
  }
  detail::Check(cudaGetLastError(), "launch MatMulNBits");
}

} // namespace

void MatMulNBits(const void *a, const uint8_t *b, const void *scales, void *y, ScalarType type,
                 int bits, int64_t rows, int64_t n, int64_t k) {
  if (!rows)
    return;
  DISPATCH(Launch(static_cast<const T *>(a), b, static_cast<const T *>(scales), static_cast<T *>(y),
                  bits, rows * n, n, k));
}

} // namespace ml_cuda_compute
