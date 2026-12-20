// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/tensor/reindex.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunTranspose(rt::RuntimeContext &ctx) {
  UnaryArity(1);
  const Tensor &x = Input(ctx, 0);
  std::vector<int64_t> fallback(x.shape.size());
  std::iota(fallback.rbegin(), fallback.rend(), 0);
  auto perm = rt::GetAttributeIntsOrDefault(*node_, "perm", fallback);
  const auto layout = TransposeLayout(Dims(x.shape), perm);
  Shape shape;
  shape.assign(layout.dims, layout.dims + layout.rank);
  Tensor y = Output(ctx, 0, x.data_type, shape);
  ml_cuda_compute::Reindex(x.device_data(), y.device_data(), rt::ElementSize(x.data_type),
                           y.element_count(), layout);
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
