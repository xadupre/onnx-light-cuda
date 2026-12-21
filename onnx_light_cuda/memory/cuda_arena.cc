// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cuda/memory/cuda_arena.h"

#include "ml_cuda_compute/runtime.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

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

// Native arenas alive in this process, so Synchronize(device) can report their errors.
std::mutex arenas_mutex;
std::vector<CudaArena *> &Arenas() {
  static std::vector<CudaArena *> arenas;
  return arenas;
}

// Error flags of destroyed arenas, kept until the next check on their device so
// that an error is not lost with the context that recorded it.
struct PendingErrors {
  int device_index;
  std::unique_ptr<rt_ns::DeviceBlock> flags;
};
std::vector<PendingErrors> &OrphanedErrors() {
  // Never destroyed: freeing CUDA memory during static destruction may fail.
  static auto *pending = new std::vector<PendingErrors>();
  return *pending;
}

CudaArena *AsNativeArena(const rt_ns::DeviceArena *arena, sym_ns::Device device) {
  if (!arena || typeid(*arena) != typeid(CudaArena) || arena->device() != device)
    return nullptr;
  return const_cast<CudaArena *>(static_cast<const CudaArena *>(arena));
}

constexpr const char *kDeviceErrorMessages[kDeviceErrorCount] = {
    "onnx_light_cuda: Gather index out of bounds.",
    "onnx_light_cuda: an integer Div, Mod or Pow encountered a zero divisor or an "
    "out-of-range integer result."};

// Reads the flags after the queued kernels; returns the first error message, or
// nullptr. The flags are cleared when one is set.
const char *ReadAndClearErrors(int device_index, void *flags_data) {
  std::array<int32_t, kDeviceErrorCount> flags{};
  ml_cuda_compute::Copy(device_index, flags.data(), flags_data, sizeof(flags),
                        ml_cuda_compute::CopyKind::kDeviceToHost);
  const auto error = std::find_if(flags.begin(), flags.end(), [](int32_t f) { return f != 0; });
  if (error == flags.end())
    return nullptr;
  ml_cuda_compute::ZeroAsync(device_index, flags_data, sizeof(flags));
  return kDeviceErrorMessages[error - flags.begin()];
}

} // namespace

CudaArena::CudaArena(sym_ns::Device device, std::size_t retention_cap)
    : rt_ns::DeviceArena((RequireGPUIndex(device, "CudaArena"), device), retention_cap) {
  std::lock_guard lock(arenas_mutex);
  Arenas().push_back(this);
}

CudaArena::~CudaArena() {
  std::lock_guard lock(arenas_mutex);
  auto &arenas = Arenas();
  arenas.erase(std::remove(arenas.begin(), arenas.end(), this), arenas.end());
  if (errors_)
    OrphanedErrors().push_back({sym_ns::GPUIndex(device()), std::move(errors_)});
}

int32_t *CudaArena::ErrorFlag(DeviceError kind) {
  std::lock_guard lock(errors_mutex_);
  if (!errors_) {
    constexpr std::size_t bytes = kDeviceErrorCount * sizeof(int32_t);
    errors_ = AllocateBlock(bytes);
    ml_cuda_compute::ZeroAsync(sym_ns::GPUIndex(device()), errors_->data(), bytes);
  }
  return static_cast<int32_t *>(errors_->data()) + static_cast<int>(kind);
}

void CudaArena::CheckDeviceErrors() {
  std::lock_guard lock(errors_mutex_);
  if (!errors_)
    return;
  if (const char *message = ReadAndClearErrors(sym_ns::GPUIndex(device()), errors_->data()))
    throw std::invalid_argument(message);
}

CudaArena *NativeCudaArena(const rt_ns::RuntimeContext &ctx) {
  return AsNativeArena(ctx.device_arena().get(), ctx.device());
}

CudaArena *NativeCudaArena(const rt_ns::Tensor &tensor) {
  const auto &storage = tensor.device_storage();
  return storage ? AsNativeArena(storage->arena(), tensor.device()) : nullptr;
}

void CheckDeviceErrors(int device_index) {
  const sym_ns::Device device = sym_ns::MakeGPUDevice(device_index);
  std::lock_guard lock(arenas_mutex);
  auto &orphans = OrphanedErrors();
  for (auto it = orphans.begin(); it != orphans.end();) {
    if (it->device_index != device_index) {
      ++it;
      continue;
    }
    const char *message = ReadAndClearErrors(device_index, it->flags->data());
    it = orphans.erase(it);
    if (message)
      throw std::invalid_argument(message);
  }
  for (CudaArena *arena : Arenas())
    if (arena->device() == device)
      arena->CheckDeviceErrors();
}

void Synchronize(int device_index) {
  ml_cuda_compute::Synchronize(device_index);
  CheckDeviceErrors(device_index);
}

std::size_t CudaArena::BackendCachedSize() const noexcept {
  return ml_cuda_compute::PoolCachedBytes(sym_ns::GPUIndex(device()));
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
  CheckDeviceErrors(device_index);
  return host;
}

} // namespace onnx_light_cuda
