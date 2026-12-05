// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"
#include <cstddef>

namespace ml_cuda_compute {

void Reindex(const void *x, void *y, std::size_t element_size, int64_t count,
             BroadcastLayout layout);

} // namespace ml_cuda_compute
