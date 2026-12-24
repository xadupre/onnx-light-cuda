// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/symbolic/sym_tensor.h"

#ifndef ONNX_LIGHT_NAMESPACE
#define ONNX_LIGHT_NAMESPACE onnx_light
#endif

namespace onnx_light_cuda {

/// CUDA onnx-light kernel for the ONNX ``Abs`` operator.
///
/// ``AbsKernel`` derives from onnx-light's ``KernelBase`` so it plugs into
/// the runtime like a built-in kernel. It runs on a ``RuntimeContext`` whose
/// device is a GPU and which owns a ``DeviceArena``: the input must already
/// live on that GPU and the output is allocated from the arena, so no tensor
/// payload crosses the host boundary. Float16 and bfloat16 clear the sign
/// bit; signed integer minima wrap like NumPy.
class AbsKernel : public ONNX_LIGHT_NAMESPACE::core::runtime::KernelBase {
public:
  using ONNX_LIGHT_NAMESPACE::core::runtime::KernelBase::KernelBase;

  AbsKernel(const ONNX_LIGHT_NAMESPACE::NodeProto &node,
            const ONNX_LIGHT_NAMESPACE::core::runtime::KernelContext &ctx);

  /// Library-qualified name recorded through ``RuntimeContext::RecordKernelUsage``.
  static constexpr const char *kName = "onnx_light_cuda::Abs";

  /// Reads the node's input on the context's GPU, allocates the output from
  /// the context's ``DeviceArena`` and launches the CUDA kernel.
  void Run(ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &rt) override;

  /// Allows the runtime to hand a released input buffer to the output: each
  /// thread reads ``x[i]`` before writing ``y[i]``.
  bool MayRunInPlace(int /*input_index*/, int output_index) const noexcept override {
    return output_index == 0;
  }

  /// Writes ``|x|`` into ``output``. Both tensors must reside on the same GPU
  /// and share ``data_type``, ``shape`` and byte size. ``output`` may alias
  /// ``x``. The launch is asynchronous on the legacy default stream.
  void operator()(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &x,
                  ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &output) const;
};

/// Registers :cpp:class:`AbsKernel` for ``Abs`` in the default ONNX domain
/// on GPU ``device``.
void RegisterAbsKernel(ONNX_LIGHT_NAMESPACE::core::symbolic::Device device);

} // namespace onnx_light_cuda
