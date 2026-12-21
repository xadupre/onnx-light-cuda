// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/memory/device_arena.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/symbolic/sym_tensor.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

#ifndef ONNX_LIGHT_NAMESPACE
#define ONNX_LIGHT_NAMESPACE onnx_light
#endif

namespace onnx_light_cuda {

/// Kind of invalid data a kernel detects on the device.
enum class DeviceError : int { kGatherIndex = 0, kIntegerArithmetic = 1 };
inline constexpr int kDeviceErrorCount = 2;

/// ``DeviceArena`` backed by CUDA's legacy-default-stream memory pool when
/// supported, or by ``cudaMalloc`` / ``cudaFree`` otherwise.
///
/// By default, released blocks go back to CUDA instead of being held by the
/// arena, where a small tensor could pin a much larger block. ``ReservedSize``
/// does not include memory cached in CUDA's pool. When supported by onnx-light,
/// ``HeldSize`` includes it. A nonzero ``retention_cap`` opts into the base
/// arena's best-fit reuse.
class CudaArena : public ONNX_LIGHT_NAMESPACE::core::runtime::DeviceArena {
public:
  explicit CudaArena(ONNX_LIGHT_NAMESPACE::core::symbolic::Device device =
                         ONNX_LIGHT_NAMESPACE::core::symbolic::Device::kGPU0,
                     std::size_t retention_cap = 0);
  ~CudaArena() override;

  /// Returns the number of device-to-device block copies performed.
  std::size_t copy_count() const noexcept { return copy_count_.load(std::memory_order_relaxed); }

  /// Returns the device flag kernels set when they detect ``kind``. Kernels
  /// running on this arena's tensors report errors without synchronizing; the
  /// flags are checked by :cpp:func:`CheckDeviceErrors`. The flags live in one
  /// small block allocated by this arena's backend on first use, not counted in
  /// the arena statistics.
  int32_t *ErrorFlag(DeviceError kind);

  /// Waits for queued kernels if an error flag was ever requested, clears the
  /// flags, and throws ``std::invalid_argument`` describing the first error set.
  void CheckDeviceErrors();

protected:
  /// Returns the memory CUDA's pool keeps cached on the arena's device, shared
  /// with every other pool allocation on that device.
  std::size_t BackendCachedSize() const noexcept;
  std::unique_ptr<ONNX_LIGHT_NAMESPACE::core::runtime::DeviceBlock>
  AllocateBlock(std::size_t bytes) override;
  void CopyBlock(ONNX_LIGHT_NAMESPACE::core::runtime::DeviceBlock &destination,
                 const ONNX_LIGHT_NAMESPACE::core::runtime::DeviceBlock &source,
                 std::size_t bytes) override;

private:
  std::atomic<std::size_t> copy_count_ = 0;
  std::mutex errors_mutex_;
  std::unique_ptr<ONNX_LIGHT_NAMESPACE::core::runtime::DeviceBlock> errors_;
};

/// Returns the context's arena if it is a :cpp:class:`CudaArena` on the
/// context's GPU, otherwise ``nullptr``.
CudaArena *NativeCudaArena(const ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &ctx);

/// Whether temporary allocations are managed by the native CUDA arena on the context's GPU.
inline bool UsesNativeCudaArena(const ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &ctx) {
  return NativeCudaArena(ctx) != nullptr;
}

/// Returns the :cpp:class:`CudaArena` that allocated ``tensor``'s storage on
/// its device, or ``nullptr``. Such storage is known CUDA device memory.
CudaArena *NativeCudaArena(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &tensor);

/// Reports the device errors recorded by every :cpp:class:`CudaArena` on
/// ``device_index``, waiting for the queued kernels of arenas that requested
/// an error flag. Errors from any context on that GPU are reported, since an
/// invalid result in one context may feed tensors read through another, and
/// so are errors pending in arenas destroyed since the last check.
void CheckDeviceErrors(int device_index);

/// Waits for every operation queued on ``device_index``, then reports the
/// device errors recorded by every :cpp:class:`CudaArena` on that GPU.
void Synchronize(int device_index);

/// Copies host tensor ``host`` into a new tensor allocated from ``ctx``'s
/// ``DeviceArena``. ``ctx`` must target a GPU and own an arena.
ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
CopyToDevice(ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &ctx,
             const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &host);

/// Copies a GPU-resident tensor into a new host tensor, waiting for every
/// kernel queued on the legacy default stream. Reports the device errors
/// recorded by every :cpp:class:`CudaArena` on the tensor's GPU.
ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
CopyToHost(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &device_tensor);

} // namespace onnx_light_cuda
