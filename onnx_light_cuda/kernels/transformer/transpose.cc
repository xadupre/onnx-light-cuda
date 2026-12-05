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
  Require(perm.size() == x.shape.size(), "Transpose perm rank mismatch.");
  Shape shape, strides;
  strides.assign(x.shape.size(), 1);
  for (size_t d = x.shape.size(); d-- > 1;)
    strides[d - 1] = strides[d] * x.shape[d];
  ml_cuda_compute::BroadcastLayout layout;
  layout.rank = static_cast<int>(perm.size());
  std::vector<bool> seen(perm.size());
  for (size_t d = 0; d < perm.size(); ++d) {
    Require(perm[d] >= 0 && perm[d] < int64_t(perm.size()) && !seen[perm[d]],
            "Transpose perm must be a permutation.");
    seen[perm[d]] = true;
    shape.push_back(x.shape[perm[d]]);
    layout.dims[d] = shape[d];
    layout.strides[d] = strides[perm[d]];
  }
  Tensor y = Output(ctx, 0, x.data_type, shape);
  ml_cuda_compute::Reindex(x.device_data(), y.device_data(), rt::ElementSize(x.data_type),
                           y.element_count(), layout);
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
