// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cuda/memory/cuda_arena.h"

#include "ml_cuda_compute/runtime.h"
#include "onnx_core/symbolic/sym_tensor.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <stdexcept>

namespace {

namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;
using onnx_light_cuda::CudaArena;
using onnx_light_cuda::DeviceError;

// Sets the flag as a kernel detecting invalid data would.
void RecordError(CudaArena &arena, DeviceError kind) {
  const int32_t invalid = 1;
  ml_cuda_compute::Copy(0, arena.ErrorFlag(kind), &invalid, sizeof(invalid),
                        ml_cuda_compute::CopyKind::kHostToDevice);
}

class OnnxLightCudaDeviceErrors : public ::testing::Test {
protected:
  void SetUp() override {
    if (ml_cuda_compute::DeviceCount() == 0)
      GTEST_SKIP() << "No CUDA device available.";
  }
};

TEST_F(OnnxLightCudaDeviceErrors, ReportedOnceBySynchronize) {
  auto arena = std::make_shared<CudaArena>(sym_ns::Device::kGPU0);
  EXPECT_NO_THROW(onnx_light_cuda::Synchronize(0));
  RecordError(*arena, DeviceError::kGatherIndex);
  EXPECT_THROW(onnx_light_cuda::Synchronize(0), std::invalid_argument);
  EXPECT_NO_THROW(onnx_light_cuda::Synchronize(0));
}

TEST_F(OnnxLightCudaDeviceErrors, SurviveTheArenaThatRecordedThem) {
  auto arena = std::make_shared<CudaArena>(sym_ns::Device::kGPU0);
  RecordError(*arena, DeviceError::kIntegerArithmetic);
  arena.reset();
  EXPECT_THROW(onnx_light_cuda::CheckDeviceErrors(0), std::invalid_argument);
  EXPECT_NO_THROW(onnx_light_cuda::CheckDeviceErrors(0));
}

TEST_F(OnnxLightCudaDeviceErrors, CleanDestroyedArenaReportsNothing) {
  auto arena = std::make_shared<CudaArena>(sym_ns::Device::kGPU0);
  arena->ErrorFlag(DeviceError::kGatherIndex);
  arena.reset();
  EXPECT_NO_THROW(onnx_light_cuda::Synchronize(0));
}

} // namespace
