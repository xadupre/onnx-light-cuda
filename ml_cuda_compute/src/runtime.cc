// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/runtime.h"

#include "cuda_check.h"

#include <cuda_runtime_api.h>

#include <cstdio>

namespace ml_cuda_compute {

int DeviceCount() noexcept {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    // Clears the sticky error so later calls report their own status.
    cudaGetLastError();
    return 0;
  }
  return count;
}

void SetDevice(int device_index) { detail::Check(cudaSetDevice(device_index), "cudaSetDevice"); }

void *Allocate(int device_index, std::size_t bytes) {
  if (bytes == 0) {
    return nullptr;
  }
  SetDevice(device_index);
  void *data = nullptr;
  detail::Check(cudaMalloc(&data, bytes), "cudaMalloc");
  return data;
}

void Free(int device_index, void *data) noexcept {
  if (data == nullptr) {
    return;
  }
  cudaError_t status = cudaSetDevice(device_index);
  if (status == cudaSuccess) {
    status = cudaFree(data);
  }
  if (status != cudaSuccess) {
    std::fprintf(stderr, "ml_cuda_compute: cudaFree failed: %s\n", cudaGetErrorString(status));
  }
}

void Copy(int device_index, void *destination, const void *source, std::size_t bytes,
          CopyKind kind) {
  if (bytes == 0) {
    return;
  }
  SetDevice(device_index);
  cudaMemcpyKind cuda_kind = cudaMemcpyDeviceToDevice;
  switch (kind) {
  case CopyKind::kHostToDevice:
    cuda_kind = cudaMemcpyHostToDevice;
    break;
  case CopyKind::kDeviceToHost:
    cuda_kind = cudaMemcpyDeviceToHost;
    break;
  case CopyKind::kDeviceToDevice:
    cuda_kind = cudaMemcpyDeviceToDevice;
    break;
  }
  detail::Check(cudaMemcpy(destination, source, bytes, cuda_kind), "cudaMemcpy");
}

void Synchronize(int device_index) {
  SetDevice(device_index);
  detail::Check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

} // namespace ml_cuda_compute
