// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Runs on the host: every check below rejects its input before reaching CUDA.

#include "onnx_light_cuda/kernels/math/abs_kernel.h"
#include "onnx_light_cuda/memory/cuda_arena.h"

#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/symbolic/sym_tensor.h"

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

namespace {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

rt_ns::Tensor HostTensor() {
  return rt_ns::Tensor::FromFloat("x", {2}, std::vector<float>{-1.0f, 1.0f});
}

TEST(OnnxLightCudaHostValidation, ArenaRequiresGpuDevice) {
  EXPECT_THROW(onnx_light_cuda::CudaArena(sym_ns::Device::kCPU), std::invalid_argument);
  EXPECT_NO_THROW(onnx_light_cuda::CudaArena(sym_ns::MakeGPUDevice(1)));
}

TEST(OnnxLightCudaHostValidation, CopyToDeviceRequiresGpuContext) {
  rt_ns::RuntimeContext ctx(rt_ns::KernelContext(rt_ns::DefaultOpset(18)));
  EXPECT_THROW(onnx_light_cuda::CopyToDevice(ctx, HostTensor()), std::invalid_argument);
}

TEST(OnnxLightCudaHostValidation, CopyToHostRequiresDeviceTensor) {
  EXPECT_THROW(onnx_light_cuda::CopyToHost(HostTensor()), std::invalid_argument);
}

TEST(OnnxLightCudaHostValidation, AbsKernelRejectsHostTensors) {
  onnx_light_cuda::AbsKernel kernel(rt_ns::KernelContext(rt_ns::DefaultOpset(18)));
  const rt_ns::Tensor x = HostTensor();
  rt_ns::Tensor y = HostTensor();
  EXPECT_THROW(kernel(x, y), std::invalid_argument);
}

} // namespace
