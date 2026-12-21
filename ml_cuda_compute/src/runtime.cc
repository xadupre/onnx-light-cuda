// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/runtime.h"

#include "cuda_check.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace ml_cuda_compute {
namespace {

bool SupportsMemoryPools(int device_index) {
  struct DeviceSupport {
    int index = -1;
    bool supported = false;
  };
  static thread_local DeviceSupport last_device;
  if (last_device.index != device_index) {
    int supported = 0;
    detail::Check(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device_index),
                  "cudaDeviceGetAttribute(cudaDevAttrMemoryPoolsSupported)");
    last_device = {device_index, supported != 0};
  }
  return last_device.supported;
}

} // namespace

int DeviceCount() noexcept {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    // Clears the sticky error so later calls report their own status.
    cudaGetLastError();
    return 0;
  }
  return count;
}

std::vector<std::string> CompiledArchitectures() {
  return {
#include "compiled_architectures.inc"
  };
}

void SetDevice(int device_index) { detail::Check(cudaSetDevice(device_index), "cudaSetDevice"); }

void RequireDevicePointer(int device_index, const void *data) {
  if (data == nullptr) {
    throw std::invalid_argument("ml_cuda_compute: expected a non-null CUDA device pointer.");
  }
  cudaPointerAttributes attributes{};
  detail::Check(cudaPointerGetAttributes(&attributes, data), "cudaPointerGetAttributes");
  if (attributes.type != cudaMemoryTypeDevice || attributes.device != device_index) {
    throw std::invalid_argument("ml_cuda_compute: expected memory on CUDA device " +
                                std::to_string(device_index) + ".");
  }
}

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

std::size_t PoolCachedBytes(int device_index) noexcept {
  int supported = 0;
  cudaMemPool_t pool = nullptr;
  std::uint64_t reserved = 0;
  std::uint64_t used = 0;
  if (cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device_index) !=
          cudaSuccess ||
      supported == 0 || cudaDeviceGetMemPool(&pool, device_index) != cudaSuccess ||
      cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) != cudaSuccess ||
      cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) != cudaSuccess) {
    // Clears the sticky error so later calls report their own status.
    cudaGetLastError();
    return 0;
  }
  return reserved > used ? static_cast<std::size_t>(reserved - used) : 0;
}

DefaultStreamAllocation::DefaultStreamAllocation(int device_index, std::size_t bytes)
    : device_index_(device_index) {
  if (bytes == 0) {
    return;
  }
  SetDevice(device_index_);
  pooled_ = SupportsMemoryPools(device_index_);
  if (pooled_) {
    detail::Check(cudaMallocAsync(&data_, bytes, cudaStreamLegacy), "cudaMallocAsync");
  } else {
    detail::Check(cudaMalloc(&data_, bytes), "cudaMalloc");
  }
}

DefaultStreamAllocation::~DefaultStreamAllocation() {
  if (!pooled_) {
    Free(device_index_, data_);
    return;
  }
  cudaError_t status = cudaSetDevice(device_index_);
  if (status == cudaSuccess) {
    status = cudaFreeAsync(data_, cudaStreamLegacy);
  }
  if (status != cudaSuccess) {
    std::fprintf(stderr, "ml_cuda_compute: cudaFreeAsync failed: %s\n", cudaGetErrorString(status));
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
    RequireDevicePointer(device_index, destination);
    cuda_kind = cudaMemcpyHostToDevice;
    break;
  case CopyKind::kDeviceToHost:
    RequireDevicePointer(device_index, source);
    cuda_kind = cudaMemcpyDeviceToHost;
    break;
  case CopyKind::kDeviceToDevice:
    RequireDevicePointer(device_index, destination);
    RequireDevicePointer(device_index, source);
    cuda_kind = cudaMemcpyDeviceToDevice;
    break;
  }
  detail::Check(cudaMemcpy(destination, source, bytes, cuda_kind), "cudaMemcpy");
}

void ZeroAsync(int device_index, void *data, std::size_t bytes) {
  if (bytes == 0)
    return;
  SetDevice(device_index);
  detail::Check(cudaMemsetAsync(data, 0, bytes, cudaStreamLegacy), "cudaMemsetAsync");
}

void Synchronize(int device_index) {
  SetDevice(device_index);
  detail::Check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

} // namespace ml_cuda_compute
