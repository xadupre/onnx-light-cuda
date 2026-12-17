// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"
#include <cstddef>

namespace ml_cuda_compute {

void Reindex(const void *x, void *y, std::size_t element_size, int64_t count,
             BroadcastLayout layout, int64_t base = 0);
void Tile(const void *x, void *y, std::size_t element_size, int64_t count, BroadcastLayout output,
          BroadcastLayout input);
void Where(const bool *condition, const void *x, const void *z, void *y, std::size_t element_size,
           int64_t count, BroadcastLayout condition_layout, BroadcastLayout x_layout,
           BroadcastLayout z_layout);
void Range(int64_t start, int64_t delta, int64_t *y, int64_t count);
void CopyRows(const void *x, void *y, std::size_t width, std::size_t pitch, int64_t rows);

} // namespace ml_cuda_compute
