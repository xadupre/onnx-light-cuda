// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"
#include <cstddef>

namespace ml_cuda_compute {

void Gather(const void *x, const int64_t *indices, void *y, std::size_t element_size, int64_t outer,
            int64_t axis, int64_t inner, int64_t index_count, int32_t *error);

} // namespace ml_cuda_compute
