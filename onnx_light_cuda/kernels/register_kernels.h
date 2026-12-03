// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/symbolic/sym_tensor.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#ifndef ONNX_LIGHT_NAMESPACE
#define ONNX_LIGHT_NAMESPACE onnx_light
#endif

namespace onnx_light_cuda {

/// Registers every shipped kernel into onnx-light's process-wide
/// ``KernelDispatchTable`` for every visible CUDA device (``GPU0`` to
/// ``GPU<n-1>``). Does nothing when no CUDA device is available.
///
/// Existing global entries are replaced. Already-resolved sessions retain
/// their cached factories and session-local registrations take precedence.
void RegisterAllKernels();

/// Registers every shipped kernel for one GPU ``device``.
void RegisterAllKernels(ONNX_LIGHT_NAMESPACE::core::symbolic::Device device);

/// Registers one shipped kernel in the process-wide dispatch table for every
/// visible CUDA device. The empty domain and ``"ai.onnx"`` are equivalent.
///
/// Returns ``true`` when at least one factory was installed. With `replace`
/// false, existing registrations are retained. Unknown domain/operator pairs
/// throw ``std::invalid_argument``.
bool RegisterKernelGlobal(const std::string &domain, const std::string &op_type,
                          bool replace = true);

/// Registers every shipped kernel in the process-wide dispatch table for
/// every visible CUDA device and returns the number of factories installed.
std::size_t RegisterAllKernelsGlobal(bool replace = true);

/// Registers one shipped kernel only on `session`, for the session's device.
///
/// The session must target a GPU (``RuntimeContextOptions::device``) and own
/// a ``DeviceArena``, otherwise ``std::invalid_argument`` is thrown. If
/// `replace` is false, an existing session-local registration is retained and
/// this function returns false.
bool RegisterKernelForSession(ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &session,
                              const std::string &domain, const std::string &op_type,
                              bool replace = true);

/// Registers every shipped kernel only on `session` and returns the number of
/// session-local registrations installed.
std::size_t
RegisterAllKernelsForSession(ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &session,
                             bool replace = true);

/// Returns the ``{op_type, library-qualified kernel name}`` pairs of every
/// kernel, e.g. ``{"Abs", "onnx_light_cuda::Abs"}``.
const std::vector<std::pair<std::string, std::string>> &RegisteredKernelNames();

} // namespace onnx_light_cuda
