// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cuda/kernels/math/abs_kernel.h"
#include "onnx_light_cuda/kernels/transformer/shape_validation.h"

#include "onnx_light_cuda/kernels/kernel_registration.h"
#include "onnx_light_cuda/memory/cuda_arena.h"

#include "ml_cuda_compute/math/abs.h"
#include "ml_cuda_compute/runtime.h"
#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/kernels/node_helpers.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace onnx_light_cuda {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

using NodeProto = ONNX_LIGHT_NAMESPACE::NodeProto;
using rt_ns::DataType;
using rt_ns::RuntimeContext;
using rt_ns::Tensor;

AbsKernel::AbsKernel(const NodeProto &node, const rt_ns::KernelContext &ctx) : KernelBase(ctx) {
  set_node(node);
}

void AbsKernel::operator()(const Tensor &x, Tensor &output) const {
  if (!x.is_device_resident() || !sym_ns::IsGPU(x.device())) {
    throw std::invalid_argument("onnx_light_cuda::AbsKernel: input must reside on a GPU.");
  }
  if (!output.is_device_resident() || output.device() != x.device()) {
    throw std::invalid_argument(
        "onnx_light_cuda::AbsKernel: output must reside on the input's GPU.");
  }
  if (output.data_type != x.data_type) {
    throw std::invalid_argument("onnx_light_cuda::AbsKernel: output dtype must match input dtype.");
  }
  if (output.shape != x.shape) {
    throw std::invalid_argument("onnx_light_cuda::AbsKernel: output shape must match input shape.");
  }
  if (output.size_bytes() != x.size_bytes()) {
    throw std::invalid_argument("onnx_light_cuda::AbsKernel: output buffer size mismatch.");
  }
  const auto n = transformer::Count(transformer::Dims(x.shape));
  transformer::Require(x.size_bytes() == transformer::FixedWidthBytes(n, x.element_size()),
                       "Abs input buffer does not match its shape and data type.");
  if (n == 0) {
    return;
  }
  const int device_index = sym_ns::GPUIndex(x.device());
  ml_cuda_compute::SetDevice(device_index);
  const void *px = x.device_data();
  void *py = output.device_data();
  // Buffers allocated by a native CudaArena are known to be device memory.
  if (!NativeCudaArena(x))
    ml_cuda_compute::RequireDevicePointer(device_index, px);
  if (!NativeCudaArena(output))
    ml_cuda_compute::RequireDevicePointer(device_index, py);
  switch (static_cast<DataType>(x.data_type)) {
  case DataType::FLOAT:
    ml_cuda_compute::AbsFloat32(static_cast<const float *>(px), static_cast<float *>(py), n);
    return;
  case DataType::DOUBLE:
    ml_cuda_compute::AbsFloat64(static_cast<const double *>(px), static_cast<double *>(py), n);
    return;
  case DataType::FLOAT16:
  case DataType::BFLOAT16:
    ml_cuda_compute::AbsFloat16Bits(static_cast<const std::uint16_t *>(px),
                                    static_cast<std::uint16_t *>(py), n);
    return;
  case DataType::INT8:
    ml_cuda_compute::AbsInt8(static_cast<const std::int8_t *>(px), static_cast<std::int8_t *>(py),
                             n);
    return;
  case DataType::INT16:
    ml_cuda_compute::AbsInt16(static_cast<const std::int16_t *>(px),
                              static_cast<std::int16_t *>(py), n);
    return;
  case DataType::INT32:
    ml_cuda_compute::AbsInt32(static_cast<const std::int32_t *>(px),
                              static_cast<std::int32_t *>(py), n);
    return;
  case DataType::INT64:
    ml_cuda_compute::AbsInt64(static_cast<const std::int64_t *>(px),
                              static_cast<std::int64_t *>(py), n);
    return;
  default:
    throw std::invalid_argument(
        "onnx_light_cuda::AbsKernel: unsupported data type " + std::to_string(x.data_type) +
        ", only FLOAT, DOUBLE, FLOAT16, BFLOAT16, INT8, INT16, INT32 and INT64 are supported.");
  }
}

void AbsKernel::Run(RuntimeContext &rt) {
  rt.RecordKernelUsage(kName);
  const NodeProto &node = *node_;
  rt_ns::RequireInputCount(node, 1);
  rt_ns::RequireOutputCount(node, 1);
  const Tensor &x = rt_ns::GetInput(node, 0, rt.tensors());
  if (!x.is_device_resident() || x.device() != rt.device()) {
    throw std::invalid_argument("onnx_light_cuda::AbsKernel: input '" + node.input(0) +
                                "' must reside on " + sym_ns::DeviceName(rt.device()) + ".");
  }
  Tensor y = rt.MakeOutputTensor(0, x.data_type, x.shape, x.size_bytes());
  (*this)(x, y);
  rt_ns::SetOutput(node, 0, std::move(y), rt);
}

void RegisterAbsKernel(sym_ns::Device device) {
  rt_ns::NodeKernelFn factory =
      [](const NodeProto &node, RuntimeContext &,
         const rt_ns::KernelContext &kernel_context) -> std::unique_ptr<rt_ns::KernelBase> {
    return std::make_unique<AbsKernel>(node, kernel_context);
  };
  KernelRegistration info;
  info.domain = "";
  info.op_type = "Abs";
  info.device = device;
  info.kernel_name = AbsKernel::kName;
  info.types = {DataType::FLOAT,   DataType::DOUBLE,   DataType::INT32, DataType::INT64,
                DataType::FLOAT16, DataType::BFLOAT16, DataType::INT8,  DataType::INT16};
  RegisterKernel(std::move(info), std::move(factory));
}

} // namespace onnx_light_cuda
