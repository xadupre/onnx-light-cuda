// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Runs on the host: these paths never reach the CUDA driver.

#include "ml_cuda_compute/math/abs.h"
#include "ml_cuda_compute/math/matmul.h"
#include "ml_cuda_compute/runtime.h"

#include <gtest/gtest.h>

namespace {

TEST(CudaRuntime, DeviceCountNeverThrows) { EXPECT_GE(ml_cuda_compute::DeviceCount(), 0); }

TEST(CudaRuntime, ZeroByteAllocationReturnsNull) {
  EXPECT_EQ(ml_cuda_compute::Allocate(0, 0), nullptr);
}

TEST(CudaRuntime, FreeNullIsNoOp) { ml_cuda_compute::Free(0, nullptr); }

TEST(CudaRuntime, ZeroByteCopyIsNoOp) {
  ml_cuda_compute::Copy(0, nullptr, nullptr, 0, ml_cuda_compute::CopyKind::kDeviceToDevice);
}

TEST(CudaRuntime, EmptyAbsLaunchesNothing) {
  ml_cuda_compute::AbsFloat32(nullptr, nullptr, 0);
  ml_cuda_compute::AbsInt64(nullptr, nullptr, 0);
}

TEST(CudaRuntime, EmptyMatMulLaunchesNothing) {
  ml_cuda_compute::MatMul(nullptr, nullptr, nullptr, ml_cuda_compute::ScalarType::Float32, 0, 1, 1,
                          false);
}

} // namespace
