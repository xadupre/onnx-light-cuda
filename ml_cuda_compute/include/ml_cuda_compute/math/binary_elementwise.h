// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

namespace ml_cuda_compute {

enum class BinaryType {
  Float16,
  Float32,
  Float64,
  BFloat16,
  Int8,
  Int16,
  Int32,
  Int64,
  UInt8,
  UInt16,
  UInt32,
  UInt64,
  Bool
};

enum class BinaryOp {
  Add,
  Sub,
  Mul,
  Div,
  Pow,
  Mod,
  Fmod,
  PRelu,
  Equal,
  Less,
  LessOrEqual,
  Greater,
  GreaterOrEqual,
  And,
  Or,
  Xor,
  BitwiseAnd,
  BitwiseOr,
  BitwiseXor,
  ShiftLeft,
  ShiftRight,
  SwiGLU,
  GeGLU,
  GeGLUTanh
};

bool IsInteger(BinaryType type);
bool IsComparison(BinaryOp op);
bool BinaryNeedsErrorBuffer(BinaryOp op, BinaryType lhs_type);

/// Comparisons write bool; other operations write the left operand type.
/// Only Pow accepts different operand types. Checked integer operations require a device
/// error flag, set to a nonzero value for invalid results and never cleared here.
void BinaryElementwise(BinaryOp op, BinaryType lhs_type, BinaryType rhs_type, const void *lhs,
                       const void *rhs, void *output, int64_t count, BroadcastLayout lhs_layout,
                       BroadcastLayout rhs_layout, int32_t *error = nullptr, float alpha = 1.f);

} // namespace ml_cuda_compute
