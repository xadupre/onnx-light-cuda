// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/tensor/gather.h"

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {
__global__ void GatherKernel(const char *x, const int64_t *indices, char *y, std::size_t bytes,
                             int64_t axis, int64_t inner, int64_t count, int64_t n,
                             int32_t *error) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x) {
    int64_t index = indices[(i / inner) % count];
    if (index < 0)
      index += axis;
    if (index < 0 || index >= axis) {
      atomicExch(error, 1);
      continue;
    }
    int64_t source = ((i / (inner * count)) * axis + index) * inner + i % inner;
    for (std::size_t j = 0; j < bytes; ++j)
      y[i * bytes + j] = x[source * bytes + j];
  }
}

} // namespace

void Gather(const void *x, const int64_t *indices, void *y, std::size_t bytes, int64_t outer,
            int64_t axis, int64_t inner, int64_t index_count, int32_t *error) {
  detail::Check(cudaMemset(error, 0, sizeof(int32_t)), "Gather validation");
  int64_t n = outer * inner * index_count;
  if (!n)
    return;
  GatherKernel<<<Blocks(n), kThreads>>>(static_cast<const char *>(x), indices,
                                        static_cast<char *>(y), bytes, axis, inner, index_count, n,
                                        error);
  detail::Check(cudaGetLastError(), "Gather");
}

} // namespace ml_cuda_compute
