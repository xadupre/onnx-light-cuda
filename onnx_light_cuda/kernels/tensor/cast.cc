// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/tensor/cast.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunCast(rt::RuntimeContext &ctx) {
  UnaryArity(1);
  const Tensor &x = Input(ctx, 0);
  int64_t to = rt::GetRequiredAttributeInt(*node_, "to");
  Require(to == DataType::BOOL || to == DataType::FLOAT || to == DataType::FLOAT16 ||
              to == DataType::BFLOAT16,
          "unsupported Cast target type.");
  Tensor y = Output(ctx, 0, static_cast<int32_t>(to), x.shape);
  if (to == DataType::BOOL) {
    Require(x.data_type == DataType::INT64, "Cast to BOOL requires INT64 input.");
    ml_cuda_compute::CastInt64ToBool(static_cast<const int64_t *>(x.device_data()),
                                     static_cast<bool *>(y.device_data()), x.element_count());
  } else if (x.data_type == DataType::INT64) {
    ml_cuda_compute::CastInt64ToFloat(static_cast<const int64_t *>(x.device_data()),
                                      y.device_data(), Type(y), x.element_count());
  } else {
    ml_cuda_compute::CastFloat(x.device_data(), y.device_data(), Type(x), Type(y),
                               x.element_count());
  }
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
