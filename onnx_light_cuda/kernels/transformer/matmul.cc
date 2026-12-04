// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/math/matmul.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunMatMul(rt::RuntimeContext &ctx) {
  rt::RequireInputCount(*node_, 2);
  rt::RequireOutputCount(*node_, 1);
  const Tensor &a = Input(ctx, 0), &b = Input(ctx, 1);
  auto type = Type(a);
  SameType(a, b);
  Require(a.shape.size() >= 2 && b.shape.size() == 2,
          "MatMul currently requires A rank >= 2 and B rank 2.");
  const bool transpose_b = node_->op_type() == "MatMulTransposedB";
  int64_t k = a.shape.back(), n = transpose_b ? b.shape[0] : b.shape[1];
  Require(k == (transpose_b ? b.shape[1] : b.shape[0]), "MatMul contraction dimension mismatch.");
  int64_t m = a.shape.product(0, a.shape.size() - 1, "MatMul rows");
  Require(std::max({m, n, k}) <= std::numeric_limits<int>::max(), "MatMul dimension too large.");
  Shape shape = a.shape;
  shape.back() = n;
  Tensor y = Output(ctx, 0, a.data_type, shape);
  ml_cuda_compute::MatMul(a.device_data(), b.device_data(), y.device_data(), type,
                          static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
                          transpose_b);
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
