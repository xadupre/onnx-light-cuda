// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/transformer/attention.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunAttention(rt::RuntimeContext &ctx) {
  Require(node_->input_size() >= 3 && node_->input_size() <= 6 && node_->output_size() >= 1 &&
              node_->output_size() <= 3,
          "Attention supports Q,K,V,mask,past_key,past_value and three outputs.");
  const Tensor &q = Input(ctx, 0), &k = Input(ctx, 1), &v = Input(ctx, 2);
  auto type = Type(q);
  SameType(q, k);
  SameType(q, v);
  Require(q.shape.size() == 3 || q.shape.size() == 4, "Attention expects rank 3 or 4.");
  Require(k.shape.size() == q.shape.size() && v.shape.size() == q.shape.size(),
          "Attention input ranks must match.");
  bool hf = q.shape.size() == 4;
  int64_t batch = q.shape[0], sequence = q.shape[hf ? 2 : 1];
  int64_t heads = hf ? q.shape[1] : rt::GetAttributeIntOrDefault(*node_, "q_num_heads", 0);
  int64_t kh = hf ? k.shape[1] : rt::GetAttributeIntOrDefault(*node_, "kv_num_heads", 0);
  Require(heads > 0 && kh > 0 && heads % kh == 0, "invalid Attention head counts.");
  Require(hf || (q.shape[2] % heads == 0 && k.shape[2] % kh == 0 && v.shape[2] % kh == 0),
          "Attention hidden dimensions must be divisible by head counts.");
  int64_t width = hf ? q.shape[3] : q.shape[2] / heads;
  int64_t vw = hf ? v.shape[3] : v.shape[2] / kh;
  int64_t current = k.shape[hf ? 2 : 1];
  Require(width > 0 && vw > 0 && k.shape[0] == batch && v.shape[0] == batch &&
              v.shape[hf ? 2 : 1] == current && (hf ? k.shape[3] : k.shape[2] / kh) == width &&
              (!hf || v.shape[1] == kh),
          "Attention Q/K/V shapes mismatch.");
  // The fused operator replaces K/V heads repeated with Unsqueeze/Tile/Reshape
  // to [0, heads, -1, width]; kv_repeated_shape holds heads, key and value widths.
  const int64_t repeats = rt::GetAttributeIntOrDefault(*node_, "kv_repeats", 0);
  if (repeats) {
    Require(node_->domain() == "onnx_light_cuda", "kv_repeats is an onnx_light_cuda attribute.");
    const std::vector<int64_t> repeated =
        rt::GetAttributeIntsOrDefault(*node_, "kv_repeated_shape", {});
    Require(hf && repeated.size() == 3 && repeated[0] == kh * repeats && repeated[1] == width &&
                repeated[2] == vw && (heads == repeated[0] || repeated[0] == 1),
            "Attention query heads must match the repeated K/V heads.");
  }
  const Tensor *pk = Optional(ctx, 4), *pv = Optional(ctx, 5), *mask = Optional(ctx, 3);
  Require((pk == nullptr) == (pv == nullptr), "Attention requires both past caches.");
  int64_t past = 0;
  if (pk) {
    SameType(q, *pk);
    SameType(q, *pv);
    Require(pk->shape.size() == 4 && pv->shape.size() == 4, "past caches must have rank 4.");
    past = pk->shape[2];
    Require(pk->shape == Shape{batch, kh, past, width} && pv->shape == Shape{batch, kh, past, vw},
            "Attention past cache shape mismatch.");
  }
  int64_t total = past + current;
  Shape scores_shape{batch, heads, sequence, total};
  ml_cuda_compute::BroadcastLayout mask_layout;
  if (mask) {
    Require(mask->data_type == DataType::BOOL || mask->data_type == q.data_type,
            "Attention mask must be BOOL or match Q's type.");
    mask_layout = Layout(mask->shape, scores_shape);
  }
  Require(rt::GetAttributeFloatOrDefault(*node_, "softcap", 0.f) == 0.f &&
              rt::GetAttributeIntOrDefault(*node_, "softmax_precision", 1) == 1,
          "Attention supports softcap=0 and FLOAT softmax.");
  float scale = rt::GetAttributeFloatOrDefault(*node_, "scale", 1.f / std::sqrt(float(width)));
  Require(std::isfinite(scale), "Attention scale must be finite.");
  int64_t causal = rt::GetAttributeIntOrDefault(*node_, "is_causal", 0);
  Require(causal == 0 || causal == 1, "invalid causal attribute.");
  Shape ys = hf ? Shape{batch, heads, sequence, vw} : Shape{batch, sequence, heads * vw};
  Tensor y = Output(ctx, 0, q.data_type, ys);
  auto cache = [&](int slot, int64_t dim) {
    Shape shape{batch, kh, total, dim};
    return HasOutput(slot) ? Output(ctx, slot, q.data_type, shape)
                           : Temporary(ctx, q.data_type, shape);
  };
  Tensor present_k = cache(1, width), present_v = cache(2, vw);
  ml_cuda_compute::AppendKV(pk ? pk->device_data() : nullptr, k.device_data(),
                            present_k.device_data(), type, batch, kh, past, current, width, hf);
  ml_cuda_compute::AppendKV(pv ? pv->device_data() : nullptr, v.device_data(),
                            present_v.device_data(), type, batch, kh, past, current, vw, hf);
  Tensor workspace;
  const bool needs_scores = ml_cuda_compute::AttentionNeedsScores(type, sequence, total, width, vw);
  if (needs_scores) {
    workspace = Temporary(ctx, DataType::FLOAT, scores_shape);
  } else {
    const int64_t floats =
        ml_cuda_compute::DecodeWorkspaceFloatsPerRow(type, sequence, total, width, vw);
    if (floats)
      workspace = Temporary(ctx, DataType::FLOAT, Shape{Count(ys) / vw, floats});
  }
  ml_cuda_compute::Attention(
      q.device_data(), present_k.device_data(), present_v.device_data(),
      mask ? mask->device_data() : nullptr, mask && mask->data_type == DataType::BOOL,
      y.device_data(),
      workspace.is_device_resident() ? static_cast<float *>(workspace.device_data()) : nullptr,
      type, batch, heads, kh, sequence, total, width, vw, scale, causal != 0, hf, mask_layout);
  if (needs_scores)
    WaitBeforeReleasingWorkspace(ctx);
  Put(ctx, 0, std::move(y));
  if (HasOutput(1))
    Put(ctx, 1, std::move(present_k));
  if (HasOutput(2))
    Put(ctx, 2, std::move(present_v));
}

} // namespace onnx_light_cuda::transformer
