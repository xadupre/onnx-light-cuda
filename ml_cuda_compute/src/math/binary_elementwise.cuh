// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "kernel_common.cuh"
#include "ml_cuda_compute/math/binary_elementwise.h"

#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ml_cuda_compute::binary_detail {
using namespace kernel_detail;

template <typename T> struct TypeTag {
  using type = T;
};

template <typename F> void DispatchType(BinaryType type, F launch) {
#define BINARY_TYPE_CASE(name, type)                                                               \
  case BinaryType::name:                                                                           \
    return launch(TypeTag<type>{})
  switch (type) {
    BINARY_TYPE_CASE(Float16, __half);
    BINARY_TYPE_CASE(Float32, float);
    BINARY_TYPE_CASE(Float64, double);
    BINARY_TYPE_CASE(BFloat16, __nv_bfloat16);
    BINARY_TYPE_CASE(Int8, int8_t);
    BINARY_TYPE_CASE(Int16, int16_t);
    BINARY_TYPE_CASE(Int32, int32_t);
    BINARY_TYPE_CASE(Int64, int64_t);
    BINARY_TYPE_CASE(UInt8, uint8_t);
    BINARY_TYPE_CASE(UInt16, uint16_t);
    BINARY_TYPE_CASE(UInt32, uint32_t);
    BINARY_TYPE_CASE(UInt64, uint64_t);
    BINARY_TYPE_CASE(Bool, bool);
  }
#undef BINARY_TYPE_CASE
  throw std::invalid_argument("Unknown CUDA binary element type.");
}

template <typename T>
constexpr bool kLowPrecision = std::is_same_v<T, __half> || std::is_same_v<T, __nv_bfloat16>;
template <typename T> constexpr bool kInteger = std::is_integral_v<T> && !std::is_same_v<T, bool>;
template <typename T> constexpr T kMinimum = std::numeric_limits<T>::min();
template <typename T> using ComputeType = std::conditional_t<kLowPrecision<T>, float, T>;
template <typename T> using Unsigned = std::conditional_t<sizeof(T) <= 4, uint32_t, uint64_t>;

template <typename T> __device__ bool Negative(T value) {
  if constexpr (std::is_signed_v<T>)
    return value < 0;
  return false;
}

template <typename T> __device__ T Invalid(int32_t *error) {
  atomicExch(error, 1);
  return T{};
}

template <typename T, typename E> __device__ T Power(T base, E exponent, int32_t *error) {
  if constexpr (std::is_floating_point_v<T> && kInteger<E>) {
    // Converting an integral exponent to floating point can lose its parity.
    const bool odd = (static_cast<uint64_t>(exponent) & 1) != 0;
    const double magnitude = pow(fabs(static_cast<double>(base)), static_cast<double>(exponent));
    return static_cast<T>(odd ? copysign(magnitude, static_cast<double>(base)) : magnitude);
  } else if constexpr (std::is_same_v<T, float>) {
    return powf(base, static_cast<float>(exponent));
  } else if constexpr (std::is_same_v<T, double>) {
    return pow(base, static_cast<double>(exponent));
  } else if constexpr (kInteger<E>) {
    const uint64_t magnitude = static_cast<uint64_t>(exponent);
    if (Negative(exponent)) {
      if (base == 0)
        return Invalid<T>(error);
      return base == 1 ? T{1} : base == -1 ? (magnitude & 1 ? T{-1} : T{1}) : T{0};
    }
    // Keep integer powers exact, including the low bits after overflow.
    Unsigned<T> result = 1, factor = static_cast<Unsigned<T>>(base);
    for (uint64_t n = magnitude; n != 0; n >>= 1) {
      if (n & 1)
        result *= factor;
      factor *= factor;
    }
    return static_cast<T>(result);
  } else {
    if (exponent == E{1})
      return base;
    const double result = pow(static_cast<double>(base), static_cast<double>(exponent));
    constexpr double lower = static_cast<double>(kMinimum<T>);
    if (!(result >= lower && result < -lower))
      return Invalid<T>(error);
    return static_cast<T>(result);
  }
}

template <BinaryOp op, typename T> __device__ T Arithmetic(T a, T b, int32_t *error) {
  if constexpr (op == BinaryOp::Add || op == BinaryOp::Sub || op == BinaryOp::Mul) {
    using U = std::conditional_t<kInteger<T>, Unsigned<T>, T>;
    const U x = static_cast<U>(a), y = static_cast<U>(b);
    if constexpr (op == BinaryOp::Add)
      return static_cast<T>(x + y);
    if constexpr (op == BinaryOp::Sub)
      return static_cast<T>(x - y);
    return static_cast<T>(x * y);
  } else if constexpr (op == BinaryOp::PRelu) {
    return Negative(a) ? Arithmetic<BinaryOp::Mul>(a, b, error) : a;
  } else if constexpr (kInteger<T>) {
    if (b == 0)
      return Invalid<T>(error);
    if constexpr (std::is_signed_v<T>) {
      if (a == kMinimum<T> && b == -1) {
        if constexpr (op == BinaryOp::Div)
          return Invalid<T>(error);
        return 0;
      }
    }
    if constexpr (op == BinaryOp::Div) {
      return static_cast<T>(a / b);
    } else {
      const T r = static_cast<T>(a % b);
      if constexpr (op == BinaryOp::Mod && std::is_signed_v<T>)
        return r && (Negative(r) != Negative(b)) ? static_cast<T>(r + b) : r;
      return r;
    }
  } else if constexpr (op == BinaryOp::Div) {
    return a / b;
  } else {
    const T r = fmod(a, b);
    if constexpr (op == BinaryOp::Mod) {
      if (r == 0)
        return copysign(T{0}, b);
      return (r < 0) != (b < 0) ? r + b : r;
    }
    return r;
  }
}

template <BinaryOp op, typename T> __device__ T Bitwise(T a, T b) {
  if constexpr (op == BinaryOp::BitwiseAnd) {
    return static_cast<T>(a & b);
  } else if constexpr (op == BinaryOp::BitwiseOr) {
    return static_cast<T>(a | b);
  } else if constexpr (op == BinaryOp::BitwiseXor) {
    return static_cast<T>(a ^ b);
  } else {
    const bool sign_fill = op == BinaryOp::ShiftRight && Negative(a);
    if (static_cast<Unsigned<T>>(b) >= sizeof(T) * 8)
      return sign_fill ? static_cast<T>(-1) : T{0};
    const auto bits = static_cast<Unsigned<T>>(a);
    if constexpr (op == BinaryOp::ShiftLeft)
      return static_cast<T>(bits << b);
    return static_cast<T>(sign_fill ? ~(~bits >> b) : bits >> b);
  }
}

template <typename Storage, typename T> __device__ T Round(T value) {
  return static_cast<T>(static_cast<Storage>(value));
}

template <BinaryOp op, typename Storage, typename T> __device__ T Gated(T a, T b, float alpha) {
  if constexpr (op == BinaryOp::SwiGLU) {
    const T scaled = Round<Storage>(Round<Storage>(static_cast<T>(alpha)) * a);
    const T sigmoid = Round<Storage>(T{1} / (T{1} + exp(-scaled)));
    return Round<Storage>(a * sigmoid) * b;
  }
  if constexpr (op == BinaryOp::GeGLUTanh) {
    return (T{0.5} * a *
            (T{1} + tanh(static_cast<T>(0.7978845608028654) *
                         (a + static_cast<T>(0.044715) * a * a * a)))) *
           b;
  }
  return (T{0.5} * a * (T{1} + erf(a * static_cast<T>(0.7071067811865475)))) * b;
}

constexpr bool Comparison(BinaryOp op) {
  return op == BinaryOp::Equal || op == BinaryOp::Less || op == BinaryOp::LessOrEqual ||
         op == BinaryOp::Greater || op == BinaryOp::GreaterOrEqual;
}

template <BinaryOp op, typename Storage, typename L, typename R>
__device__ auto Evaluate(L a, R b, int32_t *error, float alpha) {
  if constexpr (op == BinaryOp::Equal || op == BinaryOp::Xor)
    return op == BinaryOp::Equal ? a == b : a != b;
  else if constexpr (op == BinaryOp::Less)
    return a < b;
  else if constexpr (op == BinaryOp::LessOrEqual)
    return a <= b;
  else if constexpr (op == BinaryOp::Greater)
    return a > b;
  else if constexpr (op == BinaryOp::GreaterOrEqual)
    return a >= b;
  else if constexpr (op == BinaryOp::And)
    return a && b;
  else if constexpr (op == BinaryOp::Or)
    return a || b;
  else if constexpr (op == BinaryOp::Pow)
    return Power(a, b, error);
  else if constexpr (op == BinaryOp::BitwiseAnd || op == BinaryOp::BitwiseOr ||
                     op == BinaryOp::BitwiseXor || op == BinaryOp::ShiftLeft ||
                     op == BinaryOp::ShiftRight)
    return Bitwise<op>(a, b);
  else if constexpr (op == BinaryOp::SwiGLU || op == BinaryOp::GeGLU || op == BinaryOp::GeGLUTanh)
    return Gated<op, Storage>(a, b, alpha);
  else
    return Arithmetic<op>(a, b, error);
}

// A dense input needs no index decomposition. A scalar uses offset zero.
inline int LayoutMode(const BroadcastLayout &layout) {
  bool dense = true, scalar = true;
  int64_t stride = 1;
  for (int d = layout.rank - 1; d >= 0; --d) {
    if (layout.dims[d] != 1) {
      dense &= layout.strides[d] == stride;
      scalar &= layout.strides[d] == 0;
    }
    stride *= layout.dims[d];
  }
  return dense ? 1 : scalar ? 0 : -1;
}

inline int64_t RowBiasWidth(const BroadcastLayout &layout) {
  const int last = layout.rank - 1;
  if (last < 1 || layout.strides[last] != 1)
    return 0;
  for (int d = 0; d < last; ++d)
    if (layout.dims[d] != 1 && layout.strides[d] != 0)
      return 0;
  return layout.dims[last];
}

// A dense suffix repeated across leading axes only needs one modulo.
inline int64_t RepeatedSuffixSize(const BroadcastLayout &layout) {
  int64_t size = 1;
  bool repeated = false;
  for (int d = layout.rank - 1; d >= 0; --d) {
    if (layout.dims[d] == 1)
      continue;
    if (layout.strides[d] == 0) {
      repeated = true;
      continue;
    }
    if (repeated || layout.strides[d] != size)
      return 0;
    size *= layout.dims[d];
  }
  return repeated ? size : 0;
}

template <typename T, bool BiasFirst>
__global__ void RowBiasAddKernel(const T *data, const T *bias, T *out, int64_t columns,
                                 int64_t tiles_per_row, int64_t tiles) {
  for (int64_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const int64_t col = (tile % tiles_per_row) * blockDim.x + threadIdx.x;
    if (col >= columns)
      continue;
    const int64_t i = (tile / tiles_per_row) * columns + col;
    const auto x = static_cast<ComputeType<T>>(data[i]);
    const auto b = static_cast<ComputeType<T>>(bias[col]);
    out[i] = static_cast<T>(BiasFirst ? b + x : x + b);
  }
}

template <typename T, bool BiasFirst>
__global__ void RepeatedAddKernel(const T *data, const T *bias, T *out, int64_t count,
                                  uint32_t period) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(blockDim.x) * gridDim.x) {
    const auto x = static_cast<ComputeType<T>>(data[i]);
    const auto b = static_cast<ComputeType<T>>(bias[static_cast<uint32_t>(i) % period]);
    out[i] = static_cast<T>(BiasFirst ? b + x : x + b);
  }
}

template <BinaryOp op, typename L, typename R, typename Y>
__global__ void BinaryKernel(const L *a, const R *b, Y *y, int64_t n, BroadcastLayout la,
                             BroadcastLayout lb, int am, int bm, int32_t *error, float alpha) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x) {
    const auto lhs = static_cast<ComputeType<L>>(a[am < 0 ? Offset(i, la) : am * i]);
    const auto rhs = static_cast<ComputeType<R>>(b[bm < 0 ? Offset(i, lb) : bm * i]);
    y[i] = static_cast<Y>(Evaluate<op, L>(lhs, rhs, error, alpha));
  }
}

struct Arguments {
  const void *a;
  const void *b;
  void *y;
  int64_t count;
  BroadcastLayout la;
  BroadcastLayout lb;
  int32_t *error;
  float alpha;

  template <BinaryOp op, typename L, typename R = L> void Launch() const {
    using Y = std::conditional_t<Comparison(op), bool, L>;
    if (!count)
      return;
    const int am = LayoutMode(la), bm = LayoutMode(lb);
    if constexpr (op == BinaryOp::Add && (kLowPrecision<L> || std::is_same_v<L, float>)) {
      const bool bias_first = am == -1 && bm == 1;
      const int64_t columns = bias_first            ? RowBiasWidth(la)
                              : am == 1 && bm == -1 ? RowBiasWidth(lb)
                                                    : 0;
      if (columns >= kThreads && count % columns == 0) {
        const int64_t tiles_per_row = 1 + (columns - 1) / kThreads;
        const int64_t tiles = count / columns * tiles_per_row;
        const int blocks = static_cast<int>(std::min<int64_t>(tiles, 4096));
        if (bias_first)
          RowBiasAddKernel<L, true>
              <<<blocks, kThreads>>>(static_cast<const L *>(b), static_cast<const L *>(a),
                                     static_cast<L *>(y), columns, tiles_per_row, tiles);
        else
          RowBiasAddKernel<L, false>
              <<<blocks, kThreads>>>(static_cast<const L *>(a), static_cast<const L *>(b),
                                     static_cast<L *>(y), columns, tiles_per_row, tiles);
        return;
      }
      if (count <= std::numeric_limits<uint32_t>::max()) {
        const int64_t suffix = bias_first            ? RepeatedSuffixSize(la)
                               : am == 1 && bm == -1 ? RepeatedSuffixSize(lb)
                                                     : 0;
        if (suffix > 1 && suffix < count && count % suffix == 0) {
          const auto period = static_cast<uint32_t>(suffix);
          if (bias_first)
            RepeatedAddKernel<L, true>
                <<<Blocks(count), kThreads>>>(static_cast<const L *>(b), static_cast<const L *>(a),
                                              static_cast<L *>(y), count, period);
          else
            RepeatedAddKernel<L, false>
                <<<Blocks(count), kThreads>>>(static_cast<const L *>(a), static_cast<const L *>(b),
                                              static_cast<L *>(y), count, period);
          return;
        }
      }
    }
    BinaryKernel<op><<<Blocks(count), kThreads>>>(static_cast<const L *>(a),
                                                  static_cast<const R *>(b), static_cast<Y *>(y),
                                                  count, la, lb, am, bm, error, alpha);
  }
};

enum class TypeGroup { Numeric, Integer, Bool, Equality, Float, PRelu };

template <BinaryOp op, TypeGroup group, typename T> void LaunchSame(const Arguments &args) {
  constexpr bool real = std::is_floating_point_v<T> || kLowPrecision<T>;
  if constexpr ((group == TypeGroup::Numeric && (real || kInteger<T>)) ||
                (group == TypeGroup::Integer && kInteger<T>) ||
                (group == TypeGroup::Bool && std::is_same_v<T, bool>) ||
                group == TypeGroup::Equality || (group == TypeGroup::Float && real) ||
                (group == TypeGroup::PRelu && (real || (kInteger<T> && sizeof(T) >= 4)))) {
    args.Launch<op, T>();
  } else {
    throw std::invalid_argument("Unsupported CUDA binary operand type.");
  }
}

template <typename T> void LaunchPow(BinaryType rhs_type, const Arguments &args) {
  DispatchType(rhs_type, [&](auto rhs_tag) {
    using R = typename decltype(rhs_tag)::type;
    if constexpr (!std::is_same_v<R, bool>)
      args.Launch<BinaryOp::Pow, T, R>();
    else
      throw std::invalid_argument("Unsupported CUDA Pow exponent type.");
  });
}

// Keep the costlier mixed-type integer powers out of the same-type compilation jobs.
extern template void LaunchPow<int32_t>(BinaryType, const Arguments &);
extern template void LaunchPow<int64_t>(BinaryType, const Arguments &);

template <typename T>
const char *LaunchTyped(BinaryOp op, BinaryType rhs_type, const Arguments &args) {
#define BINARY_OP_CASE(op, group)                                                                  \
  case BinaryOp::op:                                                                               \
    LaunchSame<BinaryOp::op, TypeGroup::group, T>(args);                                           \
    return #op
  switch (op) {
    BINARY_OP_CASE(Add, Numeric);
    BINARY_OP_CASE(Sub, Numeric);
    BINARY_OP_CASE(Mul, Numeric);
    BINARY_OP_CASE(Div, Numeric);
    BINARY_OP_CASE(Mod, Numeric);
    BINARY_OP_CASE(Fmod, Numeric);
    BINARY_OP_CASE(PRelu, PRelu);
    BINARY_OP_CASE(Equal, Equality);
    BINARY_OP_CASE(Less, Numeric);
    BINARY_OP_CASE(LessOrEqual, Numeric);
    BINARY_OP_CASE(Greater, Numeric);
    BINARY_OP_CASE(GreaterOrEqual, Numeric);
    BINARY_OP_CASE(And, Bool);
    BINARY_OP_CASE(Or, Bool);
    BINARY_OP_CASE(Xor, Bool);
    BINARY_OP_CASE(BitwiseAnd, Integer);
    BINARY_OP_CASE(BitwiseOr, Integer);
    BINARY_OP_CASE(BitwiseXor, Integer);
    BINARY_OP_CASE(ShiftLeft, Integer);
    BINARY_OP_CASE(ShiftRight, Integer);
    BINARY_OP_CASE(SwiGLU, Float);
    BINARY_OP_CASE(GeGLU, Float);
    BINARY_OP_CASE(GeGLUTanh, Float);
  case BinaryOp::Pow:
    if constexpr (std::is_floating_point_v<T> || kLowPrecision<T> || std::is_same_v<T, int32_t> ||
                  std::is_same_v<T, int64_t>) {
      LaunchPow<T>(rhs_type, args);
      return "Pow";
    } else {
      throw std::invalid_argument("Unsupported CUDA Pow base type.");
    }
  }
#undef BINARY_OP_CASE
  throw std::invalid_argument("Unknown CUDA binary operation.");
}

// Instantiate each type in its own CUDA compilation job.
extern template const char *LaunchTyped<__half>(BinaryOp, BinaryType, const Arguments &);
extern template const char *LaunchTyped<float>(BinaryOp, BinaryType, const Arguments &);
extern template const char *LaunchTyped<double>(BinaryOp, BinaryType, const Arguments &);
extern template const char *LaunchTyped<__nv_bfloat16>(BinaryOp, BinaryType, const Arguments &);
extern template const char *LaunchTyped<int8_t>(BinaryOp, BinaryType, const Arguments &);
extern template const char *LaunchTyped<int16_t>(BinaryOp, BinaryType, const Arguments &);
extern template const char *LaunchTyped<int32_t>(BinaryOp, BinaryType, const Arguments &);
extern template const char *LaunchTyped<int64_t>(BinaryOp, BinaryType, const Arguments &);
extern template const char *LaunchTyped<uint8_t>(BinaryOp, BinaryType, const Arguments &);
extern template const char *LaunchTyped<uint16_t>(BinaryOp, BinaryType, const Arguments &);
extern template const char *LaunchTyped<uint32_t>(BinaryOp, BinaryType, const Arguments &);
extern template const char *LaunchTyped<uint64_t>(BinaryOp, BinaryType, const Arguments &);
extern template const char *LaunchTyped<bool>(BinaryOp, BinaryType, const Arguments &);

} // namespace ml_cuda_compute::binary_detail
