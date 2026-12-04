// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/tensor/gather.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunGather(rt::RuntimeContext &ctx) {
  UnaryArity(2);
  const Tensor &x = Input(ctx, 0), &indices = Input(ctx, 1);
  Require(indices.data_type == DataType::INT64, "Gather indices must be INT64.");
  Require(x.data_type != DataType::STRING, "Gather does not support STRING.");
  int64_t axis = Axis(rt::GetAttributeIntOrDefault(*node_, "axis", 0), x.shape.size());
  Shape shape;
  shape.assign(x.shape.begin(), x.shape.begin() + axis);
  for (int64_t dim : indices.shape)
    shape.push_back(dim);
  for (size_t d = axis + 1; d < x.shape.size(); ++d)
    shape.push_back(x.shape[d]);
  Tensor y = Output(ctx, 0, x.data_type, shape);
  Tensor error = ctx.MakeTemporaryTensor(DataType::INT32, {}, sizeof(int32_t));
  ml_cuda_compute::Gather(x.device_data(), static_cast<const int64_t *>(indices.device_data()),
                          y.device_data(), rt::ElementSize(x.data_type),
                          x.shape.product(0, axis, "Gather"), x.shape[axis],
                          x.shape.product(axis + 1, x.shape.size(), "Gather"),
                          indices.element_count(), static_cast<int32_t *>(error.device_data()));
  int32_t invalid = 0;
  ml_cuda_compute::Copy(sym::GPUIndex(ctx.device()), &invalid, error.device_data(), sizeof(invalid),
                        ml_cuda_compute::CopyKind::kDeviceToHost);
  Require(invalid == 0, "Gather index out of bounds.");
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
