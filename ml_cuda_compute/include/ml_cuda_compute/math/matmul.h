// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

#include <cstddef>

namespace ml_cuda_compute {

/// Largest device workspace a :cpp:func:`MatMul` may request.
inline constexpr std::size_t kMaxMatMulWorkspaceBytes = std::size_t(32) << 20;

/// Returns the device workspace, in bytes, that :cpp:func:`MatMul` needs for
/// these operands on the current device. The result depends on the shapes and
/// on the alignment of ``a``, ``b`` and ``y``; it never exceeds
/// :cpp:var:`kMaxMatMulWorkspaceBytes`. cuBLAS allocates no device memory of its
/// own, so callers allocate the workspace from their arena.
std::size_t MatMulWorkspaceSize(const void *a, const void *b, const void *y, ScalarType type, int m,
                                int n, int k, bool transpose_b = false, int batches = 1);

/// Computes row-major ``y[i] = a[i] @ op(b[i])`` for ``batches`` contiguous
/// matrices on the legacy default stream. ``workspace`` must hold at least
/// :cpp:func:`MatMulWorkspaceSize` bytes of device memory and stay valid
/// until the multiplication completes in stream order.
/// @throws std::invalid_argument if ``workspace`` is too small.
void MatMul(const void *a, const void *b, void *y, ScalarType type, int m, int n, int k,
            bool transpose_b = false, int batches = 1, void *workspace = nullptr,
            std::size_t workspace_bytes = 0);

} // namespace ml_cuda_compute
