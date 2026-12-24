// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cuda/kernels/kernel_registration.h"
#include "onnx_light_cuda/kernels/math/abs_kernel.h"
#include "onnx_light_cuda/kernels/register_kernels.h"
#include "onnx_light_cuda/memory/cuda_arena.h"

#include "ml_cuda_compute/runtime.h"
#include "onnx_core/compute/inplace_reuse_types.h"
#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_proto/onnx.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;
using ONNX_LIGHT_NAMESPACE::GraphProto;

GraphProto MakeAbsGraph() {
  GraphProto graph;
  graph.set_name("cuda_abs");
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  graph.add_node("Abs", {"x"}, {"t"});
  graph.add_node("Abs", {"t"}, {"y"});
  return graph;
}

class OnnxLightCudaAbsKernel : public ::testing::Test {
protected:
  void SetUp() override {
    if (ml_cuda_compute::DeviceCount() == 0) {
      GTEST_SKIP() << "No CUDA device available.";
    }
    arena_ = std::make_shared<onnx_light_cuda::CudaArena>(sym_ns::Device::kGPU0);
    ctx_ = std::make_unique<rt_ns::RuntimeContext>(
        rt_ns::KernelContext(rt_ns::DefaultOpset(18)),
        rt_ns::RuntimeContextOptions{.device = sym_ns::Device::kGPU0, .device_arena = arena_});
  }

  template <typename T> rt_ns::Tensor ToDevice(rt_ns::DataType type, const std::vector<T> &values) {
    rt_ns::Tensor host =
        rt_ns::MakeOutputTensor(static_cast<int32_t>(type), {static_cast<int64_t>(values.size())},
                                values.size() * sizeof(T), nullptr);
    if (!values.empty()) {
      std::copy(values.begin(), values.end(), reinterpret_cast<T *>(host.mutable_bytes()));
    }
    host.name = "x";
    return onnx_light_cuda::CopyToDevice(*ctx_, host);
  }

  template <typename T> std::vector<T> ToHost(const rt_ns::Tensor &tensor) {
    const rt_ns::Tensor host = onnx_light_cuda::CopyToHost(tensor);
    const auto *data = reinterpret_cast<const T *>(host.bytes());
    return std::vector<T>(data, data + host.element_count());
  }

  // The execution plan refers to the graph, which must outlive the session.
  const GraphProto graph_ = MakeAbsGraph();
  std::shared_ptr<onnx_light_cuda::CudaArena> arena_;
  std::unique_ptr<rt_ns::RuntimeContext> ctx_;
};

TEST_F(OnnxLightCudaAbsKernel, RunsChainedNodesInDeviceMemory) {
  ASSERT_EQ(onnx_light_cuda::RegisterAllKernelsForSession(*ctx_),
            onnx_light_cuda::CollectRegisteredKernels().size());
  ctx_->set_kernel_usage_enabled(true);
  rt_ns::RuntimeSession session(ctx_->GetExecutionPlan(graph_));

  const std::vector<float> values = {-1.0f, 2.0f, -3.5f, -0.0f, 0.25f};
  for (int run = 0; run < 3; ++run) {
    ctx_->Put("x", ToDevice(rt_ns::DataType::FLOAT, values));
    session.Run(*ctx_);
    const rt_ns::Tensor &y = ctx_->Get("y");
    ASSERT_TRUE(y.is_device_resident());
    EXPECT_EQ(y.device(), sym_ns::Device::kGPU0);
    const std::vector<float> output = ToHost<float>(y);
    ASSERT_EQ(output.size(), values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      EXPECT_EQ(output[i], std::fabs(values[i]));
      EXPECT_FALSE(std::signbit(output[i]));
    }
  }
  const std::vector<std::string> usage = ctx_->GetKernelUsage();
  EXPECT_EQ(std::count(usage.begin(), usage.end(), onnx_light_cuda::AbsKernel::kName), 6);
  EXPECT_EQ(arena_->copy_count(), 0u);
}

TEST_F(OnnxLightCudaAbsKernel, EmptyInput) {
  onnx_light_cuda::RegisterAllKernelsForSession(*ctx_);
  rt_ns::RuntimeSession session(ctx_->GetExecutionPlan(graph_));
  ctx_->Put("x", ToDevice<float>(rt_ns::DataType::FLOAT, {}));
  session.Run(*ctx_);
  EXPECT_EQ(ctx_->Get("y").element_count(), 0);
}

TEST_F(OnnxLightCudaAbsKernel, SmallAllocationDoesNotPinReleasedLargeBlock) {
  constexpr std::size_t large_bytes = 4 * 1024 * 1024;
  auto large = arena_->Allocate(large_bytes);
  large.reset();
  const auto small = arena_->Allocate(sizeof(float));
  EXPECT_EQ(arena_->ReservedSize(), sizeof(float));
  large = arena_->Allocate(large_bytes);
  EXPECT_EQ(arena_->ReservedSize(), large_bytes + sizeof(float));
}

template <typename Arena> bool CheckHeldSize(Arena &arena) {
  if constexpr (requires { arena.HeldSize(); }) {
    EXPECT_EQ(arena.HeldSize(), ml_cuda_compute::PoolCachedBytes(0));
    return true;
  }
  return false;
}

TEST_F(OnnxLightCudaAbsKernel, HeldSizeIncludesTheMemoryCachedByThePool) {
  auto large = arena_->Allocate(4 * 1024 * 1024);
  large.reset();
  // The arena gave the block back to CUDA, whose pool may keep it cached.
  EXPECT_EQ(arena_->ReservedSize(), 0u);
  if (!CheckHeldSize(*arena_))
    GTEST_SKIP() << "onnx-light does not support HeldSize";
}

TEST_F(OnnxLightCudaAbsKernel, AllTypesThroughOperator) {
  onnx_light_cuda::AbsKernel kernel(rt_ns::KernelContext(rt_ns::DefaultOpset(18)));
  auto check = [&]<typename T>(rt_ns::DataType type, std::vector<T> values,
                               std::vector<T> expected) {
    const rt_ns::Tensor x = ToDevice(type, values);
    rt_ns::Tensor y = ctx_->MakeTemporaryTensor(x.data_type, x.shape, x.size_bytes());
    kernel(x, y);
    EXPECT_EQ(ToHost<T>(y), expected) << "type " << static_cast<int>(type);
  };
  check(rt_ns::DataType::FLOAT, std::vector<float>{-1.5f, 2.0f}, std::vector<float>{1.5f, 2.0f});
  check(rt_ns::DataType::DOUBLE, std::vector<double>{-1.5, 2.0}, std::vector<double>{1.5, 2.0});
  check(rt_ns::DataType::FLOAT16, std::vector<std::uint16_t>{0xbc00, 0x3c00},
        std::vector<std::uint16_t>{0x3c00, 0x3c00});
  check(rt_ns::DataType::BFLOAT16, std::vector<std::uint16_t>{0xbf80, 0xff80},
        std::vector<std::uint16_t>{0x3f80, 0x7f80});
  check(rt_ns::DataType::INT8, std::vector<std::int8_t>{-128, -3, 4},
        std::vector<std::int8_t>{-128, 3, 4});
  check(rt_ns::DataType::INT16, std::vector<std::int16_t>{-32768, -3, 4},
        std::vector<std::int16_t>{-32768, 3, 4});
  check(rt_ns::DataType::INT32, std::vector<std::int32_t>{-3, 4}, std::vector<std::int32_t>{3, 4});
  check(rt_ns::DataType::INT64, std::vector<std::int64_t>{-3, 4}, std::vector<std::int64_t>{3, 4});
}

TEST_F(OnnxLightCudaAbsKernel, RejectsUnsupportedType) {
  onnx_light_cuda::AbsKernel kernel(rt_ns::KernelContext(rt_ns::DefaultOpset(18)));
  const rt_ns::Tensor x = ToDevice<std::uint8_t>(rt_ns::DataType::UINT8, {1, 2});
  rt_ns::Tensor y = ctx_->MakeTemporaryTensor(x.data_type, x.shape, x.size_bytes());
  EXPECT_THROW(kernel(x, y), std::invalid_argument);
}

TEST_F(OnnxLightCudaAbsKernel, RejectsHostInput) {
  onnx_light_cuda::AbsKernel kernel(rt_ns::KernelContext(rt_ns::DefaultOpset(18)));
  rt_ns::Tensor x = rt_ns::Tensor::FromFloat("x", {2}, std::vector<float>{-1.0f, 1.0f});
  rt_ns::Tensor y = ctx_->MakeTemporaryTensor(x.data_type, x.shape, x.size_bytes());
  EXPECT_THROW(kernel(x, y), std::invalid_argument);
  EXPECT_THROW(kernel(y, x), std::invalid_argument);
}

TEST_F(OnnxLightCudaAbsKernel, ElementwiseKernelsReuseReleasedInputsInPlace) {
  struct Case {
    const char *op_type;
    std::vector<std::string> inputs;
    std::vector<float> expected;
  };
  const std::vector<float> values = {-1.0f, 2.0f, -3.5f, 0.25f, -8.0f};
  const std::vector<Case> cases = {
      {"Abs", {"t"}, {1.0f, 2.0f, 3.5f, 0.25f, 8.0f}},
      {"Neg", {"t"}, {-1.0f, -2.0f, -3.5f, -0.25f, -8.0f}},
      {"Add", {"x", "t"}, {0.0f, 4.0f, 0.0f, 0.5f, 0.0f}},
  };
  for (const Case &c : cases) {
    for (const bool in_place : {false, true}) {
      SCOPED_TRACE(std::string(c.op_type) + (in_place ? " in place" : " separate"));
      GraphProto graph;
      graph.add_input()->set_name("x");
      graph.add_output()->set_name("y");
      graph.add_node("Abs", {"x"}, {"t"});
      auto &node = graph.add_node(c.op_type, c.inputs, {"y"});
      if (in_place) {
        const auto donor = c.inputs.size() - 1;
        node.add_metadata(ONNX_LIGHT_NAMESPACE::core::compute::kInPlaceReuseMetadataKey,
                          "0:" + std::to_string(donor) + ":equal");
        node.add_metadata(ONNX_LIGHT_NAMESPACE::core::compute::kReleaseAfterMetadataKey, "t");
      }
      auto arena = std::make_shared<onnx_light_cuda::CudaArena>(sym_ns::Device::kGPU0);
      rt_ns::RuntimeContext ctx(rt_ns::KernelContext(rt_ns::DefaultOpset(18)),
                                rt_ns::RuntimeContextOptions{.release_intermediates = true,
                                                             .device = sym_ns::Device::kGPU0,
                                                             .device_arena = arena});
      onnx_light_cuda::RegisterAllKernelsForSession(ctx);
      rt_ns::RuntimeSession session(ctx.GetExecutionPlan(graph));
      rt_ns::Tensor host = rt_ns::Tensor::FromFloat("x", {5}, values);
      ctx.Put("x", onnx_light_cuda::CopyToDevice(ctx, host));
      arena->ResetPeak();
      session.Run(ctx);
      EXPECT_EQ(ToHost<float>(ctx.Get("y")), c.expected);
      // x and t stay live while y is produced, unless y takes the buffer of t.
      EXPECT_EQ(arena->PeakAllocatedSize(), (in_place ? 2u : 3u) * values.size() * sizeof(float));
    }
  }
}

TEST_F(OnnxLightCudaAbsKernel, GlobalRegistrationCoversVisibleDevices) {
  EXPECT_TRUE(onnx_light_cuda::RegisterKernelGlobal("", "Abs"));
  EXPECT_FALSE(onnx_light_cuda::RegisterKernelGlobal("ai.onnx", "Abs", /*replace=*/false));
  EXPECT_EQ(onnx_light_cuda::RegisterAllKernelsGlobal(),
            static_cast<std::size_t>(ml_cuda_compute::DeviceCount()) *
                onnx_light_cuda::CollectRegisteredKernels().size());

  ctx_->set_kernel_usage_enabled(true);
  rt_ns::RuntimeSession session(ctx_->GetExecutionPlan(graph_));
  ctx_->Put("x", ToDevice<float>(rt_ns::DataType::FLOAT, {-2.0f}));
  session.Run(*ctx_);
  EXPECT_EQ(ToHost<float>(ctx_->Get("y")), std::vector<float>{2.0f});
  const std::vector<std::string> usage = ctx_->GetKernelUsage();
  EXPECT_EQ(std::count(usage.begin(), usage.end(), onnx_light_cuda::AbsKernel::kName), 2);
}

} // namespace
