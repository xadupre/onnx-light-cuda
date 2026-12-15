// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

namespace ml_cuda_compute {

inline constexpr int64_t kMaxFusedAttentionKeys = 8192;

inline constexpr bool UsesFusedAttention(int64_t total) { return total <= kMaxFusedAttentionKeys; }

bool AttentionNeedsScores(ScalarType type, int64_t sequence, int64_t total, int64_t width,
                          int64_t value_width);

int64_t DecodeWorkspaceFloatsPerRow(ScalarType type, int64_t sequence, int64_t total, int64_t width,
                                    int64_t value_width);

void AppendKV(const void *past, const void *current, void *present, ScalarType type, int64_t batch,
              int64_t heads, int64_t past_length, int64_t sequence, int64_t width,
              bool heads_first);
void Attention(const void *q, const void *k, const void *v, const void *mask, bool bool_mask,
               void *y, float *workspace, ScalarType type, int64_t batch, int64_t heads,
               int64_t kv_heads, int64_t sequence, int64_t total, int64_t width,
               int64_t value_width, float scale, bool causal, bool heads_first,
               BroadcastLayout mask_layout);

} // namespace ml_cuda_compute
