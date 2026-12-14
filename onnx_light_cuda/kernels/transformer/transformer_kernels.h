// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/symbolic/sym_tensor.h"

namespace onnx_light_cuda {
void RegisterBinaryElementwiseKernels(ONNX_LIGHT_NAMESPACE::core::symbolic::Device device);
void RegisterTransformerKernels(ONNX_LIGHT_NAMESPACE::core::symbolic::Device device);
} // namespace onnx_light_cuda
