// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "../binary_elementwise.cuh"

namespace ml_cuda_compute::binary_detail {
template const char *LaunchTyped<__nv_bfloat16>(BinaryOp, BinaryType, const Arguments &);
}
