// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/math/abs.h"
#include "ml_cuda_compute/math/matmul.h"
#include "ml_cuda_compute/math/sigmoid.h"
#include "ml_cuda_compute/runtime.h"
#include "ml_cuda_compute/tensor/reindex.h"

#include <gtest/gtest.h>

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
