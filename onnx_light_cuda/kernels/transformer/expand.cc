// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/tensor/reindex.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunExpand(rt::RuntimeContext &ctx) {
  UnaryArity(2);
  const Tensor &x = Input(ctx, 0);
  const Tensor &target = rt::GetInput(*node_, 1, ctx);
  Require(!target.is_device_resident() && target.data_type == DataType::INT64 &&
              target.shape.size() == 1 && Count(target.shape) <= int64_t(Shape::kMaxRank) &&
              target.size_bytes() == rt::PackedByteSize(DataType::INT64, Count(target.shape)),
          "Expand shape must be a host INT64 vector of rank <= 16.");
  Shape requested;
  for (int64_t i = 0; i < target.element_count(); ++i) {
    int64_t dim;
    std::memcpy(&dim, target.bytes() + i * sizeof(int64_t), sizeof(dim));
    requested.push_back(dim);
  }
  Shape shape = Broadcast(x.shape, requested);
  if (Count(shape) == x.element_count()) {
    Tensor y = x.BorrowView();
    y.shape = shape;
    Put(ctx, 0, std::move(y));
    return;
  }
  Tensor y = Output(ctx, 0, x.data_type, shape);
  ml_cuda_compute::Reindex(x.device_data(), y.device_data(), rt::ElementSize(x.data_type),
                           y.element_count(), Layout(x.shape, shape));
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
