// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <math.h>

#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__)
#define ML_CUDA_COMPUTE_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define ML_CUDA_COMPUTE_HOST_DEVICE inline
#endif

namespace ml_cuda_compute {

/// Element operation of the ``Abs`` CUDA kernel. It compiles for the host
/// too, so its semantics are unit-tested without a GPU.
///
/// * ``float`` / ``double``: ``fabs`` (clears the sign of zeros and NaNs).
/// * ``std::uint16_t``: float16 / bfloat16 bit pattern, the sign bit is cleared.
/// * signed integers: negation through the unsigned type, so the minimum
///   wraps to itself like NumPy instead of overflowing.
template <typename T> ML_CUDA_COMPUTE_HOST_DEVICE T AbsValue(T value) {
  if constexpr (std::is_same_v<T, float>) {
    return fabsf(value);
  } else if constexpr (std::is_same_v<T, double>) {
    return fabs(value);
  } else if constexpr (std::is_same_v<T, std::uint16_t>) {
    return static_cast<std::uint16_t>(value & 0x7fffu);
  } else {
    static_assert(std::is_signed_v<T> && std::is_integral_v<T>, "unsupported Abs element type");
    using U = std::make_unsigned_t<T>;
    const U bits = static_cast<U>(value);
    return value < 0 ? static_cast<T>(static_cast<U>(U{0} - bits)) : value;
  }
}

} // namespace ml_cuda_compute
