// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/runtime.h"

#include <cstddef>
#include <cstdint>

namespace ml_cuda_compute {

/// Elementwise ``y = |x|`` on device memory.
///
/// Every overload launches the same CUDA kernel on ``stream`` of the current
/// device and returns without waiting for it. ``x`` and ``y`` may alias.
/// ``n == 0`` launches nothing. Signed integer minima wrap like NumPy
/// (``|INT8_MIN| == INT8_MIN``).
/// @throws std::runtime_error when the launch fails.
void AbsFloat32(const float *x, float *y, std::size_t n, Stream stream = nullptr);
void AbsFloat64(const double *x, double *y, std::size_t n, Stream stream = nullptr);
/// Clears the sign bit of 16-bit floating-point values (float16 and bfloat16).
void AbsFloat16Bits(const std::uint16_t *x, std::uint16_t *y, std::size_t n,
                    Stream stream = nullptr);
void AbsInt8(const std::int8_t *x, std::int8_t *y, std::size_t n, Stream stream = nullptr);
void AbsInt16(const std::int16_t *x, std::int16_t *y, std::size_t n, Stream stream = nullptr);
void AbsInt32(const std::int32_t *x, std::int32_t *y, std::size_t n, Stream stream = nullptr);
void AbsInt64(const std::int64_t *x, std::int64_t *y, std::size_t n, Stream stream = nullptr);

} // namespace ml_cuda_compute
