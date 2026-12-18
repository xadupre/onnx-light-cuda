// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cuda/memory/cuda_arena.h"

#include "ml_cuda_compute/runtime.h"

#include <stdexcept>
#include <string>
#include <typeinfo>

namespace onnx_light_cuda {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

namespace {

class CudaBlock final : public rt_ns::DeviceBlock {
public:
  CudaBlock(int device_index, std::size_t bytes)
      : bytes_(bytes), allocation_(device_index, bytes) {}

  CudaBlock(const CudaBlock &) = delete;
  CudaBlock &operator=(const CudaBlock &) = delete;

  void *data() const noexcept override { return allocation_.data(); }
  std::size_t size_bytes() const noexcept override { return bytes_; }

private:
  std::size_t bytes_;
  ml_cuda_compute::DefaultStreamAllocation allocation_;
};

int RequireGPUIndex(sym_ns::Device device, const char *where) {
  if (!sym_ns::IsGPU(device)) {
    throw std::invalid_argument(std::string(where) + ": expected a GPU device, got " +
                                sym_ns::DeviceName(device) + ".");
  }
  return sym_ns::GPUIndex(device);
}

} // namespace

CudaArena::CudaArena(sym_ns::Device device, std::size_t retention_cap)
    : rt_ns::DeviceArena((RequireGPUIndex(device, "CudaArena"), device), retention_cap) {}

CudaArena::~CudaArena() = default;

bool UsesNativeCudaArena(const rt_ns::RuntimeContext &ctx) {
  const auto &arena = ctx.device_arena();
  return arena && typeid(*arena) == typeid(CudaArena) && arena->device() == ctx.device();
}

std::unique_ptr<rt_ns::DeviceBlock> CudaArena::AllocateBlock(std::size_t bytes) {
  return std::make_unique<CudaBlock>(sym_ns::GPUIndex(device()), bytes);
}

void CudaArena::CopyBlock(rt_ns::DeviceBlock &destination, const rt_ns::DeviceBlock &source,
                          std::size_t bytes) {
  ml_cuda_compute::Copy(sym_ns::GPUIndex(device()), destination.data(), source.data(), bytes,
                        ml_cuda_compute::CopyKind::kDeviceToDevice);
  copy_count_.fetch_add(1, std::memory_order_relaxed);
}

rt_ns::Tensor CopyToDevice(rt_ns::RuntimeContext &ctx, const rt_ns::Tensor &host) {
  const int device_index = RequireGPUIndex(ctx.device(), "CopyToDevice");
  if (!ctx.device_arena()) {
    throw std::invalid_argument("CopyToDevice: the context has no DeviceArena.");
  }
  if (host.is_device_resident()) {
    throw std::invalid_argument("CopyToDevice: the tensor already resides on a device.");
  }
  if (host.data_type == static_cast<int32_t>(rt_ns::DataType::STRING)) {
    throw std::invalid_argument("CopyToDevice: STRING tensors cannot be copied to a GPU.");
  }
  rt_ns::Tensor device_tensor =
      ctx.MakeTemporaryTensor(host.data_type, host.shape, host.size_bytes());
  device_tensor.name = host.name;
  if (host.size_bytes() != 0) {
    ml_cuda_compute::Copy(device_index, device_tensor.device_data(), host.bytes(),
                          host.size_bytes(), ml_cuda_compute::CopyKind::kHostToDevice);
  }
  return device_tensor;
}

rt_ns::Tensor CopyToHost(const rt_ns::Tensor &device_tensor) {
  if (!device_tensor.is_device_resident()) {
    throw std::invalid_argument("CopyToHost: the tensor does not reside on a device.");
  }
  const int device_index = RequireGPUIndex(device_tensor.device(), "CopyToHost");
  rt_ns::Tensor host = rt_ns::MakeOutputTensor(device_tensor.data_type, device_tensor.shape,
                                               device_tensor.size_bytes(), nullptr);
  host.name = device_tensor.name;
  if (device_tensor.size_bytes() != 0) {
    ml_cuda_compute::Copy(device_index, host.mutable_bytes(), device_tensor.device_data(),
                          device_tensor.size_bytes(), ml_cuda_compute::CopyKind::kDeviceToHost);
  }
  return host;
}

} // namespace onnx_light_cuda
