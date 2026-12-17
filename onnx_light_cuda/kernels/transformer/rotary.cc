// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/transformer/rotary_embedding.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunHalfRotary(rt::RuntimeContext &ctx) {
  UnaryArity(3);
  const Tensor &x = Input(ctx, 0), &cos = Input(ctx, 1), &sin = Input(ctx, 2);
  const auto type = Type(x);
  SameType(x, cos);
  SameType(x, sin);
  Require(!x.shape.empty() && x.shape.back() % 2 == 0,
          "HalfRotaryEmbedding requires an even last dimension.");
  const Shape shape = Broadcast(Broadcast(x.shape, cos.shape), sin.shape);
  Tensor y = Output(ctx, 0, x.data_type, shape);
  if (y.element_count())
    ml_cuda_compute::HalfRotaryEmbedding(x.device_data(), cos.device_data(), sin.device_data(),
                                         y.device_data(), type, y.element_count(), x.shape.back(),
                                         Layout(x.shape, shape), Layout(cos.shape, shape),
                                         Layout(sin.shape, shape));
  Put(ctx, 0, std::move(y));
}

void TransformerKernel::RunRotary(rt::RuntimeContext &ctx) {
  Require(node_->input_size() == 3 || (node_->input_size() == 4 && node_->input(3).empty()),
          "RotaryEmbedding currently requires pre-gathered sin/cos caches.");
  rt::RequireOutputCount(*node_, 1);
  const Tensor &x = Input(ctx, 0), &cos = Input(ctx, 1), &sin = Input(ctx, 2);
  auto type = Type(x);
  SameType(x, cos);
  SameType(x, sin);
  Require(x.shape.size() == 3 || x.shape.size() == 4, "RotaryEmbedding expects rank 3 or 4.");
  bool heads_first = x.shape.size() == 4;
  int64_t heads = heads_first ? x.shape[1] : rt::GetAttributeIntOrDefault(*node_, "num_heads", 0);
  Require(heads > 0 && (heads_first || x.shape[2] % heads == 0), "invalid rotary head count.");
  int64_t batch = x.shape[0], sequence = x.shape[heads_first ? 2 : 1];
  int64_t width = heads_first ? x.shape[3] : x.shape[2] / heads;
  int64_t rotary = rt::GetAttributeIntOrDefault(*node_, "rotary_embedding_dim", 0);
  if (rotary == 0)
    rotary = width;
  Require(rotary > 0 && rotary <= width && rotary % 2 == 0, "invalid rotary dimension.");
  Require(cos.shape == Shape{batch, sequence, rotary / 2} && sin.shape == cos.shape,
          "RotaryEmbedding cache shape mismatch.");
  int64_t interleaved = rt::GetAttributeIntOrDefault(*node_, "interleaved", 0);
  Require(interleaved == 0 || interleaved == 1, "invalid interleaved attribute.");
  Tensor y = Output(ctx, 0, x.data_type, x.shape);
  ml_cuda_compute::RotaryEmbedding(x.device_data(), cos.device_data(), sin.device_data(),
                                   y.device_data(), type, batch, sequence, heads, width, rotary,
                                   interleaved != 0, heads_first);
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
