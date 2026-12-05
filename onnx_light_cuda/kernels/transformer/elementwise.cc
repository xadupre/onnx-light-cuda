// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/math/mul.h"
#include "ml_cuda_compute/math/sigmoid.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunElementwise(rt::RuntimeContext &ctx) {
  bool mul = node_->op_type() == "Mul";
  UnaryArity(mul ? 2 : 1);
  const Tensor &x = Input(ctx, 0);
  auto type = Type(x);
  const Tensor &b = mul ? Input(ctx, 1) : x;
  SameType(x, b);
  Shape shape = Broadcast(x.shape, b.shape);
  Tensor y = Output(ctx, 0, x.data_type, shape);
  if (mul)
    ml_cuda_compute::Multiply(x.device_data(), b.device_data(), y.device_data(), type,
                              y.element_count(), Layout(x.shape, shape), Layout(b.shape, shape));
  else
    ml_cuda_compute::Sigmoid(x.device_data(), y.device_data(), type, y.element_count());
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
