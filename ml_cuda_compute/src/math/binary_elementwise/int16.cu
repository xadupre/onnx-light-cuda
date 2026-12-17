// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "../binary_elementwise.cuh"

namespace ml_cuda_compute::binary_detail {
template const char *LaunchTyped<int16_t>(BinaryOp, BinaryType, const Arguments &);
}
