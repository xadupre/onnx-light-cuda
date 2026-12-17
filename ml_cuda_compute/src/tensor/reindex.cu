// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/tensor/reindex.h"

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {
__device__ void CopyElement(const char *x, char *y, std::size_t bytes, int64_t source,
                            int64_t destination) {
  for (std::size_t j = 0; j < bytes; ++j)
    y[destination * bytes + j] = x[source * bytes + j];
}

__global__ void ReindexKernel(const char *x, char *y, std::size_t bytes, int64_t n,
                              BroadcastLayout layout, int64_t base) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x)
    CopyElement(x, y, bytes, base + Offset(i, layout), i);
}

__global__ void TileKernel(const char *x, char *y, std::size_t bytes, int64_t n,
                           BroadcastLayout output, BroadcastLayout input) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x) {
    int64_t source = 0, index = i;
    for (int d = output.rank - 1; d >= 0; --d) {
      source += (index % output.dims[d] % input.dims[d]) * input.strides[d];
      index /= output.dims[d];
    }
    CopyElement(x, y, bytes, source, i);
  }
}

__global__ void WhereKernel(const bool *c, const char *x, const char *z, char *y, std::size_t bytes,
                            int64_t n, BroadcastLayout lc, BroadcastLayout lx, BroadcastLayout lz) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x) {
    if (c[Offset(i, lc)])
      CopyElement(x, y, bytes, Offset(i, lx), i);
    else
      CopyElement(z, y, bytes, Offset(i, lz), i);
  }
}

__global__ void RangeKernel(uint64_t start, uint64_t delta, int64_t *y, int64_t n) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x)
    y[i] = static_cast<int64_t>(start + uint64_t(i) * delta);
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

void Reindex(const void *x, void *y, std::size_t bytes, int64_t count, BroadcastLayout layout,
             int64_t base) {
  if (!count)
    return;
  if (!base && layout.rank == 2 && layout.strides[0] == 1 && layout.strides[1] == layout.dims[0] &&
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
                                             bytes, count, layout, base);
  detail::Check(cudaGetLastError(), "Reindex");
}

void Tile(const void *x, void *y, std::size_t bytes, int64_t count, BroadcastLayout output,
          BroadcastLayout input) {
  if (!count)
    return;
  TileKernel<<<Blocks(count), kThreads>>>(static_cast<const char *>(x), static_cast<char *>(y),
                                          bytes, count, output, input);
  detail::Check(cudaGetLastError(), "Tile");
}

void Where(const bool *condition, const void *x, const void *z, void *y, std::size_t bytes,
           int64_t count, BroadcastLayout lc, BroadcastLayout lx, BroadcastLayout lz) {
  if (!count)
    return;
  WhereKernel<<<Blocks(count), kThreads>>>(condition, static_cast<const char *>(x),
                                           static_cast<const char *>(z), static_cast<char *>(y),
                                           bytes, count, lc, lx, lz);
  detail::Check(cudaGetLastError(), "Where");
}

void Range(int64_t start, int64_t delta, int64_t *y, int64_t count) {
  if (!count)
    return;
  RangeKernel<<<Blocks(count), kThreads>>>(static_cast<uint64_t>(start),
                                           static_cast<uint64_t>(delta), y, count);
  detail::Check(cudaGetLastError(), "Range");
}

void CopyRows(const void *x, void *y, std::size_t width, std::size_t pitch, int64_t rows) {
  detail::Check(cudaMemcpy2DAsync(y, pitch, x, width, width, rows, cudaMemcpyDeviceToDevice),
                "Concat");
}

} // namespace ml_cuda_compute
