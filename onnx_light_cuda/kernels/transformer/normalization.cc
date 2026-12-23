// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/math/binary_elementwise.h"
#include "ml_cuda_compute/math/rms_normalization.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
namespace {
ml_cuda_compute::BinaryType BinaryTypeOf(ml_cuda_compute::ScalarType type) {
  switch (type) {
  case ml_cuda_compute::ScalarType::Float16:
    return ml_cuda_compute::BinaryType::Float16;
  case ml_cuda_compute::ScalarType::BFloat16:
    return ml_cuda_compute::BinaryType::BFloat16;
  default:
    return ml_cuda_compute::BinaryType::Float32;
  }
}
} // namespace

void TransformerKernel::RunRMS(rt::RuntimeContext &ctx) {
  bool skip = node_->op_type() == "SkipSimplifiedLayerNormalization";
  // The fused onnx_light_cuda operators replace a Cast/Div/Sqrt decomposition
  // that rounds the normalized value before scaling, and may broadcast the residual.
  const bool fused = node_->domain() == "onnx_light_cuda";
  Require(node_->input_size() >= (skip ? 3 : 2) && node_->input_size() <= (skip ? 4 : 2),
          "invalid normalization input count.");
  Require(node_->output_size() >= 1 && node_->output_size() <= (skip ? 4 : 1),
          "unsupported normalization output count.");
  const Tensor *x_input = &Input(ctx, 0), &scale = Input(ctx, skip ? 2 : 1);
  const Tensor *residual = skip ? &Input(ctx, 1) : nullptr;
  Tensor broadcast_sum;
  if (fused && residual && residual->shape != x_input->shape) {
    // Forms the broadcast residual first, then normalizes it without a skip input.
    SameType(*x_input, *residual);
    Require(!HasOutput(1) && !HasOutput(2) && node_->input_size() == 3,
            "broadcast residual normalization supports only the sum output.");
    const Shape shape = Broadcast(x_input->shape, residual->shape);
    broadcast_sum = HasOutput(3) ? Output(ctx, 3, x_input->data_type, shape)
                                 : Temporary(ctx, x_input->data_type, shape);
    if (broadcast_sum.element_count())
      ml_cuda_compute::BinaryElementwise(
          ml_cuda_compute::BinaryOp::Add, BinaryTypeOf(Type(*x_input)),
          BinaryTypeOf(Type(*x_input)), x_input->device_data(), residual->device_data(),
          broadcast_sum.device_data(), broadcast_sum.element_count(), Layout(x_input->shape, shape),
          Layout(residual->shape, shape));
    x_input = &broadcast_sum;
    residual = nullptr;
  }
  const Tensor &x = *x_input;
  auto type = Type(x);
  SameType(x, scale);
  Require(!x.shape.empty(), "normalization input must not be scalar.");
  int64_t axis = skip ? static_cast<int64_t>(x.shape.size()) - 1
                      : Axis(rt::GetAttributeIntOrDefault(*node_, "axis", -1), x.shape.size());
  int64_t width = x.shape.product(axis, x.shape.size(), "RMS width");
  Require(width > 0 && scale.element_count() == width, "invalid normalization scale shape.");
  Require(rt::GetAttributeIntOrDefault(*node_, "stash_type", 1) == 1,
          "normalization requires FLOAT accumulation.");
  const Tensor *bias = skip ? Optional(ctx, 3) : nullptr;
  if (residual) {
    SameType(x, *residual);
    Require(x.shape == residual->shape, "normalization residual shape mismatch.");
  }
  if (bias) {
    SameType(x, *bias);
    Require(bias->shape == Shape{width}, "normalization bias shape mismatch.");
  }
  float epsilon = rt::GetAttributeFloatOrDefault(*node_, "epsilon", skip ? 1e-12f : 1e-5f);
  Require(std::isfinite(epsilon) && epsilon >= 0, "epsilon must be finite and nonnegative.");
  int64_t rows = x.shape.product(0, axis, "RMS rows");
  Tensor y = Output(ctx, 0, x.data_type, x.shape), sum, inv, mean;
  if (residual && HasOutput(3))
    sum = Output(ctx, 3, x.data_type, x.shape);
  Shape stats = x.shape;
  for (size_t d = axis; d < stats.size(); ++d)
    stats[d] = 1;
  if (skip && HasOutput(1))
    mean = Output(ctx, 1, DataType::FLOAT, stats);
  if (skip && HasOutput(2))
    inv = Output(ctx, 2, DataType::FLOAT, stats);
  ml_cuda_compute::RMSNormalization(
      x.device_data(), scale.device_data(), residual ? residual->device_data() : nullptr,
      bias ? bias->device_data() : nullptr, y.device_data(),
      sum.is_device_resident() ? sum.device_data() : nullptr,
      mean.is_device_resident() ? static_cast<float *>(mean.device_data()) : nullptr,
      inv.is_device_resident() ? static_cast<float *>(inv.device_data()) : nullptr, type, rows,
      width, epsilon, fused || (!skip && !bias));
  if (broadcast_sum.is_device_resident() && !HasOutput(3))
    WaitBeforeReleasingWorkspace(ctx);
  Put(ctx, 0, std::move(y));
  if (skip && HasOutput(1))
    Put(ctx, 1, std::move(mean));
  if (skip && HasOutput(2))
    Put(ctx, 2, std::move(inv));
  if (skip && HasOutput(3))
    Put(ctx, 3, std::move(residual ? sum : broadcast_sum));
}

} // namespace onnx_light_cuda::transformer
