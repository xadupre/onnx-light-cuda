// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "binary_elementwise.cuh"
#include "ml_cuda_compute/math/add.h"
#include "ml_cuda_compute/math/mul.h"

namespace ml_cuda_compute {
namespace {

BinaryType FromFloatType(ScalarType type) {
  switch (type) {
  case ScalarType::Float16:
    return BinaryType::Float16;
  case ScalarType::Float32:
    return BinaryType::Float32;
  case ScalarType::BFloat16:
    return BinaryType::BFloat16;
  }
  throw std::invalid_argument("Unknown CUDA floating point type.");
}

} // namespace

bool IsInteger(BinaryType type) { return type >= BinaryType::Int8 && type <= BinaryType::UInt64; }

bool IsComparison(BinaryOp op) { return binary_detail::Comparison(op); }

bool BinaryNeedsErrorBuffer(BinaryOp op, BinaryType lhs_type) {
  return IsInteger(lhs_type) && (op == BinaryOp::Div || op == BinaryOp::Mod ||
                                 op == BinaryOp::Fmod || op == BinaryOp::Pow);
}

void BinaryElementwise(BinaryOp op, BinaryType lhs_type, BinaryType rhs_type, const void *lhs,
                       const void *rhs, void *output, int64_t count, BroadcastLayout lhs_layout,
                       BroadcastLayout rhs_layout, int32_t *error, float alpha) {
  if (op != BinaryOp::Pow && lhs_type != rhs_type)
    throw std::invalid_argument("CUDA binary operand types must match except for Pow.");
  if (BinaryNeedsErrorBuffer(op, lhs_type)) {
    if (!error)
      throw std::invalid_argument("Checked CUDA binary operation requires an error buffer.");
    detail::Check(cudaMemset(error, 0, sizeof(*error)), "binary elementwise validation");
  }
  const binary_detail::Arguments args{lhs,        rhs,        output, count,
                                      lhs_layout, rhs_layout, error,  alpha};
  binary_detail::DispatchType(lhs_type, [&](auto tag) {
    using T = typename decltype(tag)::type;
    const char *name = binary_detail::LaunchTyped<T>(op, rhs_type, args);
    if (count)
      detail::Check(cudaGetLastError(), name);
  });
}

void Add(const void *a, const void *b, void *y, ScalarType type, int64_t count, BroadcastLayout la,
         BroadcastLayout lb) {
  const auto dtype = FromFloatType(type);
  BinaryElementwise(BinaryOp::Add, dtype, dtype, a, b, y, count, la, lb);
}

void Multiply(const void *a, const void *b, void *y, ScalarType type, int64_t count,
              BroadcastLayout la, BroadcastLayout lb) {
  const auto dtype = FromFloatType(type);
  BinaryElementwise(BinaryOp::Mul, dtype, dtype, a, b, y, count, la, lb);
}

} // namespace ml_cuda_compute
