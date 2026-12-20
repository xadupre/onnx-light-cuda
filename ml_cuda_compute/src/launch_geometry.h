// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>

namespace ml_cuda_compute::kernel_detail {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 4096;

constexpr uint64_t CeilDiv(uint64_t n, unsigned divisor) {
  return n / divisor + (n % divisor != 0);
}

constexpr int Blocks(uint64_t n) {
  return static_cast<int>(std::min<uint64_t>(CeilDiv(n, kThreads), kMaxBlocks));
}

struct TransposeGrid {
  unsigned x = 0, y = 0;
};

constexpr TransposeGrid TiledTransposeGrid(uint64_t columns, uint64_t rows) {
  const auto x = CeilDiv(columns, 32), y = CeilDiv(rows, 32);
  if (!x || !y || x > 2147483647 || y > 65535)
    return {};
  return {static_cast<unsigned>(x), static_cast<unsigned>(y)};
}

} // namespace ml_cuda_compute::kernel_detail
