// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

#if defined(__CUDACC__)
#define ML_CUDA_OFFSET_HOST_DEVICE __host__ __device__ inline
#else
#define ML_CUDA_OFFSET_HOST_DEVICE inline
#endif

namespace ml_cuda_compute::kernel_detail {

ML_CUDA_OFFSET_HOST_DEVICE int64_t Offset(int64_t i, const BroadcastLayout &layout) {
  int64_t offset = 0;
  for (int d = layout.rank - 1; d >= 0; --d) {
    offset += (i % layout.dims[d]) * layout.strides[d];
    i /= layout.dims[d];
  }
  return offset;
}

} // namespace ml_cuda_compute::kernel_detail

#undef ML_CUDA_OFFSET_HOST_DEVICE
