// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/math/abs.h"
#include "ml_cuda_compute/math/matmul.h"
#include "ml_cuda_compute/math/sigmoid.h"
#include "ml_cuda_compute/runtime.h"
#include "ml_cuda_compute/tensor/reindex.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

TEST(CudaRuntime, DeviceCountNeverThrows) { EXPECT_GE(ml_cuda_compute::DeviceCount(), 0); }

TEST(CudaRuntime, CompiledArchitecturesUseNvccNames) {
  const std::vector<std::string> architectures = ml_cuda_compute::CompiledArchitectures();
  ASSERT_FALSE(architectures.empty());
  for (const std::string &name : architectures) {
    EXPECT_TRUE(name.rfind("sm_", 0) == 0 || name.rfind("compute_", 0) == 0) << name;
  }
}

TEST(CudaRuntime, ZeroByteAllocationReturnsNull) {
  EXPECT_EQ(ml_cuda_compute::Allocate(0, 0), nullptr);
}

TEST(CudaRuntime, FreeNullIsNoOp) { ml_cuda_compute::Free(0, nullptr); }

TEST(CudaRuntime, PoolCachedBytesReturnsZeroForInvalidDevice) {
  EXPECT_EQ(ml_cuda_compute::PoolCachedBytes(-1), 0u);
}

TEST(CudaRuntime, PoolCachedBytesReturnsZeroWithoutPoolSupport) {
  const int count = ml_cuda_compute::DeviceCount();
  for (int device = 0; device < count; ++device) {
    int supported = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device),
              cudaSuccess);
    if (!supported) {
      EXPECT_EQ(ml_cuda_compute::PoolCachedBytes(device), 0u);
      return;
    }
  }
  GTEST_SKIP() << "No device without memory pool support";
}

TEST(CudaRuntime, PoolCachedBytesMatchesCudaCounters) {
#if __has_include(<cuda4cpu.hpp>)
  GTEST_SKIP() << "cuda4cpu does not retain memory in CUDA pools";
#endif
  const int count = ml_cuda_compute::DeviceCount();
  int device = 0;
  for (; device < count; ++device) {
    int supported = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device),
              cudaSuccess);
    if (supported)
      break;
  }
  if (device == count)
    GTEST_SKIP() << "No device with memory pool support";

  ASSERT_EQ(cudaSetDevice(device), cudaSuccess);
  cudaMemPool_t pool = nullptr;
  ASSERT_EQ(cudaDeviceGetMemPool(&pool, device), cudaSuccess);
  std::uint64_t threshold = 0;
  ASSERT_EQ(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold),
            cudaSuccess);
  struct RestoreThreshold {
    cudaMemPool_t pool;
    std::uint64_t threshold;
    ~RestoreThreshold() {
      EXPECT_EQ(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold),
                cudaSuccess);
    }
  } restore{pool, threshold};
  std::uint64_t keep_cached = std::numeric_limits<std::uint64_t>::max();
  ASSERT_EQ(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep_cached),
            cudaSuccess);
  {
    ml_cuda_compute::DefaultStreamAllocation allocation(device, 4 * 1024 * 1024);
    ASSERT_NE(allocation.data(), nullptr);
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::uint64_t reserved = 0;
  std::uint64_t used = 0;
  ASSERT_EQ(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved),
            cudaSuccess);
  ASSERT_EQ(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used), cudaSuccess);
  ASSERT_GT(reserved, used);
  EXPECT_EQ(ml_cuda_compute::PoolCachedBytes(device), reserved - used);
}

TEST(CudaRuntime, ZeroByteCopyIsNoOp) {
  ml_cuda_compute::Copy(0, nullptr, nullptr, 0, ml_cuda_compute::CopyKind::kDeviceToDevice);
}

TEST(CudaRuntime, RejectsNullDevicePointer) {
  EXPECT_THROW(ml_cuda_compute::RequireDevicePointer(0, nullptr), std::invalid_argument);
}

TEST(CudaRuntime, ChecksMemoryTypeAndDevice) {
  if (ml_cuda_compute::DeviceCount() == 0) {
    GTEST_SKIP() << "No CUDA device";
  }
  int host = 0;
  void *device = ml_cuda_compute::Allocate(0, sizeof(host));
  EXPECT_NO_THROW(ml_cuda_compute::RequireDevicePointer(0, device));
  EXPECT_THROW(ml_cuda_compute::RequireDevicePointer(1, device), std::invalid_argument);
  EXPECT_THROW(ml_cuda_compute::RequireDevicePointer(0, &host), std::invalid_argument);
  using ml_cuda_compute::CopyKind;
  EXPECT_THROW(ml_cuda_compute::Copy(0, &host, &host, sizeof(host), CopyKind::kHostToDevice),
               std::invalid_argument);
  EXPECT_THROW(ml_cuda_compute::Copy(0, &host, &host, sizeof(host), CopyKind::kDeviceToHost),
               std::invalid_argument);
  EXPECT_THROW(ml_cuda_compute::Copy(0, device, &host, sizeof(host), CopyKind::kDeviceToDevice),
               std::invalid_argument);
  ml_cuda_compute::Free(0, device);
}

TEST(CudaRuntime, EmptyAbsLaunchesNothing) {
  ml_cuda_compute::AbsFloat32(nullptr, nullptr, 0);
  ml_cuda_compute::AbsInt64(nullptr, nullptr, 0);
}

TEST(CudaRuntime, NegativeLaunchCountsAreRejected) {
  EXPECT_THROW(ml_cuda_compute::Sigmoid(nullptr, nullptr, ml_cuda_compute::ScalarType::Float32, -1),
               std::invalid_argument);
  EXPECT_THROW(ml_cuda_compute::Range(0, 1, nullptr, -1), std::invalid_argument);
}

TEST(CudaRuntime, EmptyMatMulLaunchesNothing) {
  ml_cuda_compute::MatMul(nullptr, nullptr, nullptr, ml_cuda_compute::ScalarType::Float32, 0, 1, 1,
                          false);
}

} // namespace
