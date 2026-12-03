// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cuda/kernels/kernel_registration.h"

#include "onnx_light_cuda/kernels/register_kernels.h"

#include "onnx_proto/onnx_helper.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace onnx_light_cuda {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

namespace {

KernelRegistrationScope *&CurrentScope() {
  static thread_local KernelRegistrationScope *current = nullptr;
  return current;
}

} // namespace

KernelRegistrationScope::KernelRegistrationScope(std::vector<KernelRegistration> *inventory) {
  if (CurrentScope() != nullptr) {
    return;
  }
  owns_ = true;
  inventory_ = inventory;
  CurrentScope() = this;
}

KernelRegistrationScope::KernelRegistrationScope(
    std::vector<KernelFactoryRegistration> *factories) {
  if (CurrentScope() != nullptr) {
    return;
  }
  owns_ = true;
  factories_ = factories;
  CurrentScope() = this;
}

KernelRegistrationScope::~KernelRegistrationScope() {
  if (owns_) {
    CurrentScope() = nullptr;
  }
}

void RegisterKernel(KernelRegistration info, rt_ns::NodeKernelFn fn) {
  info.domain = ONNX_LIGHT_NAMESPACE::NormaliseDomain(info.domain);
  if (!sym_ns::IsGPU(info.device)) {
    throw std::invalid_argument("onnx_light_cuda::RegisterKernel: '" + info.op_type +
                                "' must be registered for a GPU device.");
  }

  std::optional<KernelRegistrationScope> fallback_scope;
  if (CurrentScope() == nullptr) {
    fallback_scope.emplace();
  }
  KernelRegistrationScope *scope = CurrentScope();

  const auto key = std::make_tuple(info.domain, info.op_type, info.device, info.since_version,
                                   info.until_version);
  if (!scope->seen_.insert(key).second) {
    throw std::invalid_argument("onnx_light_cuda::RegisterKernel: duplicate registration for "
                                "domain '" +
                                info.domain + "', operator '" + info.op_type + "', device " +
                                sym_ns::DeviceName(info.device) + ".");
  }

  if (scope->inventory_ != nullptr) {
    scope->inventory_->push_back(std::move(info));
    return;
  }
  if (scope->factories_ != nullptr) {
    scope->factories_->push_back({std::move(info), std::move(fn)});
    return;
  }
  rt_ns::RegisterKernelFn(info.domain, info.op_type, info.device, std::move(fn), true);
}

std::vector<KernelRegistration> CollectRegisteredKernels(sym_ns::Device device) {
  std::vector<KernelRegistration> inventory;
  {
    KernelRegistrationScope scope(&inventory);
    RegisterAllKernels(device);
  }
  std::sort(inventory.begin(), inventory.end(),
            [](const KernelRegistration &a, const KernelRegistration &b) {
              return std::tie(a.domain, a.op_type, a.device, a.kernel_name, a.since_version,
                              a.until_version) < std::tie(b.domain, b.op_type, b.device,
                                                          b.kernel_name, b.since_version,
                                                          b.until_version);
            });
  return inventory;
}

std::vector<KernelFactoryRegistration> CollectKernelFactories(sym_ns::Device device) {
  std::vector<KernelFactoryRegistration> factories;
  {
    KernelRegistrationScope scope(&factories);
    RegisterAllKernels(device);
  }
  return factories;
}

} // namespace onnx_light_cuda
