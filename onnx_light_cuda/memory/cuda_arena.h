// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/memory/device_arena.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/symbolic/sym_tensor.h"

#include <atomic>
#include <cstddef>
#include <limits>
#include <memory>

#ifndef ONNX_LIGHT_NAMESPACE
#define ONNX_LIGHT_NAMESPACE onnx_light
#endif

namespace onnx_light_cuda {

/// ``DeviceArena`` backed by ``cudaMalloc`` / ``cudaFree``.
///
/// onnx-light allocates device memory only through an arena. The base class
/// reuses released blocks and only calls :cpp:func:`AllocateBlock` when none
/// fits, so a steady-state run does not call ``cudaMalloc``. Pass it as
/// ``RuntimeContextOptions::device_arena`` together with the same ``device``.
class CudaArena : public ONNX_LIGHT_NAMESPACE::core::runtime::DeviceArena {
public:
  explicit CudaArena(ONNX_LIGHT_NAMESPACE::core::symbolic::Device device =
                         ONNX_LIGHT_NAMESPACE::core::symbolic::Device::kGPU0,
                     std::size_t retention_cap = std::numeric_limits<std::size_t>::max());
  ~CudaArena() override;

  /// Returns the number of device-to-device block copies performed.
  std::size_t copy_count() const noexcept { return copy_count_.load(std::memory_order_relaxed); }

protected:
  std::unique_ptr<ONNX_LIGHT_NAMESPACE::core::runtime::DeviceBlock>
  AllocateBlock(std::size_t bytes) override;
  void CopyBlock(ONNX_LIGHT_NAMESPACE::core::runtime::DeviceBlock &destination,
                 const ONNX_LIGHT_NAMESPACE::core::runtime::DeviceBlock &source,
                 std::size_t bytes) override;

private:
  std::atomic<std::size_t> copy_count_ = 0;
};

/// Copies host tensor ``host`` into a new tensor allocated from ``ctx``'s
/// ``DeviceArena``. ``ctx`` must target a GPU and own an arena.
ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
CopyToDevice(ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &ctx,
             const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &host);

/// Copies a GPU-resident tensor into a new host tensor, waiting for every
/// kernel queued on the legacy default stream.
ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
CopyToHost(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &device_tensor);

} // namespace onnx_light_cuda
