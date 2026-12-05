// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/tensor/reindex.h"

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {
__global__ void ReindexKernel(const char *x, char *y, std::size_t bytes, int64_t n,
                              BroadcastLayout layout) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x) {
    int64_t source = Offset(i, layout);
    for (std::size_t j = 0; j < bytes; ++j)
      y[i * bytes + j] = x[source * bytes + j];
  }
}

template <typename T>
__global__ void Transpose2DKernel(const T *x, T *y, int64_t rows, int64_t columns) {
  __shared__ T tile[32][33];
  for (int i = 0; i < 32; i += 8) {
    int64_t input_row = int64_t(blockIdx.y) * 32 + threadIdx.y + i;
    int64_t input_column = int64_t(blockIdx.x) * 32 + threadIdx.x;
    if (input_row < rows && input_column < columns)
      tile[threadIdx.y + i][threadIdx.x] = x[input_row * columns + input_column];
  }
  __syncthreads();
  for (int i = 0; i < 32; i += 8) {
    int64_t output_row = int64_t(blockIdx.x) * 32 + threadIdx.y + i;
    int64_t output_column = int64_t(blockIdx.y) * 32 + threadIdx.x;
    if (output_row < columns && output_column < rows)
      y[output_row * rows + output_column] = tile[threadIdx.x][threadIdx.y + i];
  }
}

} // namespace

void Reindex(const void *x, void *y, std::size_t bytes, int64_t count, BroadcastLayout layout) {
  if (!count)
    return;
  if (layout.rank == 2 && layout.strides[0] == 1 && layout.strides[1] == layout.dims[0] &&
      layout.dims[1] <= int64_t(65535) * 32 &&
      (bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8)) {
    dim3 threads(32, 8);
    dim3 blocks(static_cast<unsigned>((layout.dims[0] + 31) / 32),
                static_cast<unsigned>((layout.dims[1] + 31) / 32));
    if (bytes == 2) {
      Transpose2DKernel<<<blocks, threads>>>(static_cast<const uint16_t *>(x),
                                             static_cast<uint16_t *>(y), layout.dims[1],
                                             layout.dims[0]);
    } else if (bytes == 4) {
      Transpose2DKernel<<<blocks, threads>>>(static_cast<const uint32_t *>(x),
                                             static_cast<uint32_t *>(y), layout.dims[1],
                                             layout.dims[0]);
    } else if (bytes == 8) {
      Transpose2DKernel<<<blocks, threads>>>(static_cast<const uint64_t *>(x),
                                             static_cast<uint64_t *>(y), layout.dims[1],
                                             layout.dims[0]);
    } else {
      Transpose2DKernel<<<blocks, threads>>>(static_cast<const uint8_t *>(x),
                                             static_cast<uint8_t *>(y), layout.dims[1],
                                             layout.dims[0]);
    }
    detail::Check(cudaGetLastError(), "Reindex transpose");
    return;
  }
  ReindexKernel<<<Blocks(count), kThreads>>>(static_cast<const char *>(x), static_cast<char *>(y),
                                             bytes, count, layout);
  detail::Check(cudaGetLastError(), "Reindex");
}

} // namespace ml_cuda_compute
