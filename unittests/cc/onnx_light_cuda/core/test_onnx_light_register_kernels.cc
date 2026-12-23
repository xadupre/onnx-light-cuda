// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cuda/kernels/kernel_registration.h"
#include "onnx_light_cuda/kernels/math/abs_kernel.h"
#include "onnx_light_cuda/kernels/register_kernels.h"

#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/symbolic/sym_tensor.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

// None of these tests need a GPU: collection never installs or runs a kernel.

TEST(OnnxLightCudaRegisterKernels, InventoryListsAbs) {
  const std::vector<onnx_light_cuda::KernelRegistration> records =
      onnx_light_cuda::CollectRegisteredKernels();
  ASSERT_EQ(records.size(), 50u);
  const onnx_light_cuda::KernelRegistration &abs = records[0];
  EXPECT_EQ(abs.domain, "ai.onnx");
  EXPECT_EQ(abs.op_type, "Abs");
  EXPECT_EQ(abs.device, sym_ns::Device::kGPU0);
  EXPECT_EQ(abs.kernel_name, onnx_light_cuda::AbsKernel::kName);
  EXPECT_EQ(abs.types.size(), 8u);
  EXPECT_FALSE(abs.since_version.has_value());
  EXPECT_FALSE(abs.until_version.has_value());
}

TEST(OnnxLightCudaRegisterKernels, InventoryListsCudaFusedOperators) {
  const auto records = onnx_light_cuda::CollectRegisteredKernels();
  for (const std::string op_type :
       {"SwiGLU", "Attention", "RMSNormalization", "SkipSimplifiedLayerNormalization"}) {
    const auto kernel = std::find_if(records.begin(), records.end(), [&](const auto &record) {
      return record.domain == "onnx_light_cuda" && record.op_type == op_type;
    });
    ASSERT_NE(kernel, records.end()) << op_type;
    EXPECT_EQ(kernel->since_version, 1) << op_type;
  }
}

TEST(OnnxLightCudaRegisterKernels, InventoryFollowsRequestedDevice) {
  const auto records = onnx_light_cuda::CollectRegisteredKernels(sym_ns::MakeGPUDevice(3));
  ASSERT_EQ(records.size(), 50u);
  for (const auto &record : records)
    EXPECT_EQ(record.device, sym_ns::MakeGPUDevice(3));
}

TEST(OnnxLightCudaRegisterKernels, RegisteredKernelNames) {
  const auto &names = onnx_light_cuda::RegisteredKernelNames();
  ASSERT_EQ(names.size(), 50u);
  EXPECT_EQ(names[0], (std::pair<std::string, std::string>{"Abs", "onnx_light_cuda::Abs"}));
}

TEST(OnnxLightCudaRegisterKernels, RejectsDuplicateRegistration) {
  std::vector<onnx_light_cuda::KernelRegistration> inventory;
  onnx_light_cuda::KernelRegistrationScope scope(&inventory);
  onnx_light_cuda::RegisterAbsKernel(sym_ns::Device::kGPU0);
  EXPECT_THROW(onnx_light_cuda::RegisterAbsKernel(sym_ns::Device::kGPU0), std::invalid_argument);
  EXPECT_EQ(inventory.size(), 1u);
}

TEST(OnnxLightCudaRegisterKernels, RejectsCpuDevice) {
  std::vector<onnx_light_cuda::KernelRegistration> inventory;
  onnx_light_cuda::KernelRegistrationScope scope(&inventory);
  EXPECT_THROW(onnx_light_cuda::RegisterAbsKernel(sym_ns::Device::kCPU), std::invalid_argument);
  EXPECT_TRUE(inventory.empty());
}

TEST(OnnxLightCudaRegisterKernels, UnknownOperatorThrows) {
  EXPECT_THROW(onnx_light_cuda::RegisterKernelGlobal("", "Exp"), std::invalid_argument);
}

TEST(OnnxLightCudaRegisterKernels, SessionMustTargetGpu) {
  rt_ns::RuntimeContext ctx(rt_ns::KernelContext(rt_ns::DefaultOpset(18)));
  EXPECT_THROW(onnx_light_cuda::RegisterAllKernelsForSession(ctx), std::invalid_argument);
  EXPECT_THROW(onnx_light_cuda::RegisterKernelForSession(ctx, "", "Abs"), std::invalid_argument);
}

} // namespace
