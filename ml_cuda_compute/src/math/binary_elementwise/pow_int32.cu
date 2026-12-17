// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "../binary_elementwise.cuh"

namespace ml_cuda_compute::binary_detail {
template void LaunchPow<int32_t>(BinaryType, const Arguments &);
}
