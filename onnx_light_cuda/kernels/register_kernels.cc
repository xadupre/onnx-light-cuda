// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cuda/kernels/register_kernels.h"

#include "onnx_light_cuda/kernels/kernel_registration.h"
#include "onnx_light_cuda/kernels/math/abs_kernel.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernels.h"

#include "ml_cuda_compute/runtime.h"
#include "onnx_proto/onnx_helper.h"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace onnx_light_cuda {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

namespace {

std::vector<sym_ns::Device> VisibleDevices() {
  std::vector<sym_ns::Device> devices;
  const int count = ml_cuda_compute::DeviceCount();
  for (int i = 0; i < count; ++i) {
    devices.push_back(sym_ns::MakeGPUDevice(i));
  }
  return devices;
}

KernelFactoryRegistration FindFactory(const std::string &domain, const std::string &op_type,
                                      sym_ns::Device device) {
  const std::string normalized_domain = ONNX_LIGHT_NAMESPACE::NormaliseDomain(domain);
  for (KernelFactoryRegistration &entry : CollectKernelFactories(device)) {
    if (entry.info.domain == normalized_domain && entry.info.op_type == op_type) {
      return std::move(entry);
    }
  }
  throw std::invalid_argument("onnx_light_cuda: unknown kernel '" + normalized_domain + ":" +
                              op_type + "'.");
}

bool InstallForSession(rt_ns::RuntimeContext &session, KernelFactoryRegistration entry,
                       bool replace) {
  const std::string key = entry.info.domain + ":" + entry.info.op_type;
  if (!replace && session.custom_kernels().find(key) != session.custom_kernels().end()) {
    return false;
  }
  return session.RegisterKernelFn(entry.info.domain, entry.info.op_type, entry.info.device,
                                  std::move(entry.factory), replace);
}

sym_ns::Device SessionDevice(const rt_ns::RuntimeContext &session) {
  if (!sym_ns::IsGPU(session.device()) || !session.device_arena()) {
    throw std::invalid_argument("onnx_light_cuda: the session must target a GPU device and own a "
                                "DeviceArena, got device " +
                                sym_ns::DeviceName(session.device()) + ".");
  }
  return session.device();
}

} // namespace

void RegisterAllKernels(sym_ns::Device device) {
  KernelRegistrationScope scope;
  RegisterAbsKernel(device);
  RegisterTransformerKernels(device);
}

void RegisterAllKernels() {
  for (sym_ns::Device device : VisibleDevices()) {
    RegisterAllKernels(device);
  }
}

bool RegisterKernelGlobal(const std::string &domain, const std::string &op_type, bool replace) {
  // Validates the pair even when no device is visible.
  FindFactory(domain, op_type, sym_ns::Device::kGPU0);
  bool installed = false;
  for (sym_ns::Device device : VisibleDevices()) {
    KernelFactoryRegistration entry = FindFactory(domain, op_type, device);
    installed |= rt_ns::RegisterKernelFn(entry.info.domain, entry.info.op_type, entry.info.device,
                                         std::move(entry.factory), replace);
  }
  return installed;
}

std::size_t RegisterAllKernelsGlobal(bool replace) {
  std::size_t count = 0;
  for (sym_ns::Device device : VisibleDevices()) {
    for (KernelFactoryRegistration &entry : CollectKernelFactories(device)) {
      count += rt_ns::RegisterKernelFn(entry.info.domain, entry.info.op_type, entry.info.device,
                                       std::move(entry.factory), replace)
                   ? 1
                   : 0;
    }
  }
  return count;
}

bool RegisterKernelForSession(rt_ns::RuntimeContext &session, const std::string &domain,
                              const std::string &op_type, bool replace) {
  return InstallForSession(session, FindFactory(domain, op_type, SessionDevice(session)), replace);
}

std::size_t RegisterAllKernelsForSession(rt_ns::RuntimeContext &session, bool replace) {
  std::size_t count = 0;
  for (KernelFactoryRegistration &entry : CollectKernelFactories(SessionDevice(session))) {
    count += InstallForSession(session, std::move(entry), replace) ? 1 : 0;
  }
  return count;
}

const std::vector<std::pair<std::string, std::string>> &RegisteredKernelNames() {
  static const std::vector<std::pair<std::string, std::string>> names = [] {
    std::vector<std::pair<std::string, std::string>> result;
    for (const KernelRegistration &record : CollectRegisteredKernels()) {
      result.emplace_back(record.op_type, record.kernel_name);
    }
    return result;
  }();
  return names;
}

} // namespace onnx_light_cuda
