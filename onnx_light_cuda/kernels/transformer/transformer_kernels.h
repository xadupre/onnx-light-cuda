// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/symbolic/sym_tensor.h"

namespace onnx_light_cuda {
void RegisterTransformerKernels(ONNX_LIGHT_NAMESPACE::core::symbolic::Device device);
}
