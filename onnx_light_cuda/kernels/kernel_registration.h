// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/symbolic/sym_tensor.h"

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#ifndef ONNX_LIGHT_NAMESPACE
#define ONNX_LIGHT_NAMESPACE onnx_light
#endif

namespace onnx_light_cuda {

/// Structured metadata describing one onnx-light-cuda kernel registration.
///
/// Every ``Register*Kernel`` function builds one of these and hands it to
/// :cpp:func:`RegisterKernel` together with the node factory, so this record
/// always mirrors exactly what is (or would be) installed into onnx-light's
/// shared ``KernelDispatchTable``.
struct KernelRegistration {
  /// ONNX operator domain. The empty string is normalised to ``"ai.onnx"``.
  std::string domain;
  /// ONNX operator type name, e.g. ``"Abs"``.
  std::string op_type;
  /// GPU device the kernel is registered for.
  ONNX_LIGHT_NAMESPACE::core::symbolic::Device device =
      ONNX_LIGHT_NAMESPACE::core::symbolic::Device::kGPU0;
  /// Library-qualified C++ kernel class name (e.g. ``AbsKernel::kName``).
  std::string kernel_name;
  /// Element types the kernel accepts for its primary tensor operands.
  std::vector<ONNX_LIGHT_NAMESPACE::core::runtime::DataType> types;
  /// Inclusive opset lower bound, ``std::nullopt`` when unbounded.
  std::optional<std::int64_t> since_version;
  /// Inclusive opset upper bound, ``std::nullopt`` when unbounded.
  std::optional<std::int64_t> until_version;
};

struct KernelFactoryRegistration {
  KernelRegistration info;
  ONNX_LIGHT_NAMESPACE::core::runtime::NodeKernelFn factory;
};

/// RAII scope bounding one kernel-registration pass.
///
/// A scope either installs kernels (default), collects their metadata
/// (``inventory``) or collects their factories (``factories``). Nested scopes
/// reuse the outermost one so a collection pass never installs anything.
class KernelRegistrationScope {
public:
  explicit KernelRegistrationScope(std::vector<KernelRegistration> *inventory = nullptr);
  explicit KernelRegistrationScope(std::vector<KernelFactoryRegistration> *factories);
  ~KernelRegistrationScope();

  KernelRegistrationScope(const KernelRegistrationScope &) = delete;
  KernelRegistrationScope &operator=(const KernelRegistrationScope &) = delete;

private:
  friend void RegisterKernel(KernelRegistration info,
                             ONNX_LIGHT_NAMESPACE::core::runtime::NodeKernelFn fn);

  using MetadataKey =
      std::tuple<std::string, std::string, ONNX_LIGHT_NAMESPACE::core::symbolic::Device,
                 std::optional<std::int64_t>, std::optional<std::int64_t>>;
  std::set<MetadataKey> seen_;
  std::vector<KernelRegistration> *inventory_ = nullptr;
  std::vector<KernelFactoryRegistration> *factories_ = nullptr;
  bool owns_ = false;
};

/// Registers `info` for the shared onnx-light dispatch table.
///
/// Installs `fn` for ``(info.domain, info.op_type, info.device)`` unless the
/// active :cpp:class:`KernelRegistrationScope` collects metadata or
/// factories. A repeated registration within one pass throws
/// ``std::invalid_argument`` before any mutation.
void RegisterKernel(KernelRegistration info, ONNX_LIGHT_NAMESPACE::core::runtime::NodeKernelFn fn);

/// Returns the metadata of every kernel registered for ``device``, sorted by
/// ``(domain, op_type, device, kernel_name)``, without mutating the dispatch
/// table and without requiring a GPU.
std::vector<KernelRegistration>
CollectRegisteredKernels(ONNX_LIGHT_NAMESPACE::core::symbolic::Device device =
                             ONNX_LIGHT_NAMESPACE::core::symbolic::Device::kGPU0);

/// Returns the factories of every kernel registered for ``device``.
std::vector<KernelFactoryRegistration>
CollectKernelFactories(ONNX_LIGHT_NAMESPACE::core::symbolic::Device device);

} // namespace onnx_light_cuda
