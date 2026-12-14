// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/transformer/attention.h"

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {
template <typename T>
__global__ void AppendKernel(const T *past, const T *current, T *present, int64_t n, int64_t heads,
                             int64_t past_length, int64_t sequence, int64_t width,
                             bool heads_first) {
  int64_t total = past_length + sequence;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x) {
    int64_t d = i % width, t = (i / width) % total;
    int64_t bh = i / (width * total);
    if (t < past_length) {
      present[i] = past[(bh * past_length + t) * width + d];
    } else {
      int64_t b = bh / heads, h = bh % heads;
      int64_t row = heads_first ? (bh * sequence + t - past_length)
                                : ((b * sequence + t - past_length) * heads + h);
      present[i] = current[row * width + d];
    }
  }
}

template <typename T>
__global__ void ScoresKernel(const T *q, const T *k, const void *mask, bool bool_mask,
                             float *scores, int64_t n, int64_t heads, int64_t kv_heads,
                             int64_t sequence, int64_t total, int64_t width, float scale,
                             bool causal, bool heads_first, BroadcastLayout mask_layout) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x) {
    int64_t t = i % total, s = (i / total) % sequence;
    int64_t h = (i / (total * sequence)) % heads;
    int64_t b = i / (total * sequence * heads);
    int64_t qr = heads_first ? (b * heads + h) * sequence + s : (b * sequence + s) * heads + h;
    int64_t kr = ((b * kv_heads + h / (heads / kv_heads)) * total + t);
    float dot = 0;
    for (int64_t d = 0; d < width; ++d)
      dot += Read(q, qr * width + d) * Read(k, kr * width + d);
    dot *= scale;
    if (mask) {
      int64_t mi = Offset(i, mask_layout);
      dot += bool_mask ? (static_cast<const bool *>(mask)[mi] ? 0.f : -INFINITY)
                       : Read(static_cast<const T *>(mask), mi);
    }
    if (causal && t > s + total - sequence)
      dot = -INFINITY;
    scores[i] = dot;
  }
}

__global__ void SoftmaxKernel(float *scores, int64_t rows, int64_t total) {
  __shared__ float partial[kThreads];
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    float largest = -INFINITY;
    for (int64_t t = threadIdx.x; t < total; t += blockDim.x)
      largest = fmaxf(largest, scores[row * total + t]);
    partial[threadIdx.x] = largest;
    __syncthreads();
    for (int s = kThreads / 2; s; s /= 2) {
      if (threadIdx.x < s)
        partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + s]);
      __syncthreads();
    }
    largest = partial[0];
    __syncthreads();
    __syncthreads();
    float sum = 0;
    for (int64_t t = threadIdx.x; t < total; t += blockDim.x) {
      float p = largest == -INFINITY ? 0.f : expf(scores[row * total + t] - largest);
      scores[row * total + t] = p;
      sum += p;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int s = kThreads / 2; s; s /= 2) {
      if (threadIdx.x < s)
        partial[threadIdx.x] += partial[threadIdx.x + s];
      __syncthreads();
    }
    sum = partial[0];
    for (int64_t t = threadIdx.x; t < total; t += blockDim.x)
      scores[row * total + t] = sum == 0 ? 0 : scores[row * total + t] / sum;
    __syncthreads();
  }
}

template <typename T>
__global__ void ValuesKernel(const float *scores, const T *v, T *y, int64_t n, int64_t heads,
                             int64_t kv_heads, int64_t sequence, int64_t total, int64_t width,
                             bool heads_first) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(blockDim.x) * gridDim.x) {
    int64_t d = i % width, row = i / width;
    int64_t b = row / (sequence * heads);
    int64_t h = heads_first ? (row / sequence) % heads : row % heads;
    int64_t s = heads_first ? row % sequence : (row / heads) % sequence;
    int64_t sr = (b * heads + h) * sequence + s;
    int64_t vr = (b * kv_heads + h / (heads / kv_heads)) * total;
    float value = 0;
    for (int64_t t = 0; t < total; ++t)
      value += scores[sr * total + t] * Read(v, (vr + t) * width + d);
    y[i] = Write<T>(value);
  }
}

template <typename T>
__global__ void FusedAttentionKernel(const T *q, const T *k, const T *v, const void *mask,
                                     bool bool_mask, T *y, int64_t heads, int64_t kv_heads,
                                     int64_t rows, int64_t sequence, int64_t total, int64_t width,
                                     int64_t value_width, float scale, bool causal,
                                     bool heads_first, BroadcastLayout mask_layout) {
  extern __shared__ float scores[];
  __shared__ float partial[kThreads];
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t b = row / (heads * sequence);
    const int64_t h = (row / sequence) % heads;
    const int64_t s = row % sequence;
    const int64_t q_row =
        heads_first ? (b * heads + h) * sequence + s : (b * sequence + s) * heads + h;
    const int64_t kv_head = h / (heads / kv_heads);
    for (int64_t t = threadIdx.x; t < total; t += blockDim.x) {
      if (causal && t > s + total - sequence) {
        scores[t] = -INFINITY;
        continue;
      }
      float dot = 0.f;
      const int64_t k_row = (b * kv_heads + kv_head) * total + t;
      for (int64_t d = 0; d < width; ++d)
        dot += Read(q, q_row * width + d) * Read(k, k_row * width + d);
      dot *= scale;
      const int64_t score_index = row * total + t;
      if (mask) {
        const int64_t mi = Offset(score_index, mask_layout);
        dot += bool_mask ? (static_cast<const bool *>(mask)[mi] ? 0.f : -INFINITY)
                         : Read(static_cast<const T *>(mask), mi);
      }
      scores[t] = dot;
    }
    __syncthreads();
    float largest = -INFINITY;
    for (int64_t t = threadIdx.x; t < total; t += blockDim.x)
      largest = fmaxf(largest, scores[t]);
    partial[threadIdx.x] = largest;
    __syncthreads();
    for (int stride = kThreads / 2; stride; stride /= 2) {
      if (threadIdx.x < stride)
        partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + stride]);
      __syncthreads();
    }
    largest = partial[0];
    __syncthreads();
    float sum = 0.f;
    for (int64_t t = threadIdx.x; t < total; t += blockDim.x) {
      const float probability = largest == -INFINITY ? 0.f : expf(scores[t] - largest);
      scores[t] = probability;
      sum += probability;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = kThreads / 2; stride; stride /= 2) {
      if (threadIdx.x < stride)
        partial[threadIdx.x] += partial[threadIdx.x + stride];
      __syncthreads();
    }
    sum = partial[0];
    if (sum != 0.f) {
      for (int64_t t = threadIdx.x; t < total; t += blockDim.x)
        scores[t] /= sum;
    }
    __syncthreads();
    for (int64_t d = threadIdx.x; d < value_width; d += blockDim.x) {
      float value = 0.f;
      if (sum != 0.f) {
        for (int64_t t = 0; t < total; ++t) {
          const int64_t value_row = (b * kv_heads + kv_head) * total + t;
          value += scores[t] * Read(v, value_row * value_width + d);
        }
      }
      const int64_t output_row =
          heads_first ? (b * heads + h) * sequence + s : (b * sequence + s) * heads + h;
      y[output_row * value_width + d] = Write<T>(value);
    }
    __syncthreads();
  }
}

} // namespace

void AppendKV(const void *past, const void *current, void *present, ScalarType type, int64_t batch,
              int64_t heads, int64_t past_length, int64_t sequence, int64_t width,
              bool heads_first) {
  int64_t n = batch * heads * (past_length + sequence) * width;
  if (!n)
    return;
  DISPATCH((AppendKernel<<<Blocks(n), kThreads>>>(
      static_cast<const T *>(past), static_cast<const T *>(current), static_cast<T *>(present), n,
      heads, past_length, sequence, width, heads_first)));
  detail::Check(cudaGetLastError(), "AppendKV");
}

void Attention(const void *q, const void *k, const void *v, const void *mask, bool bool_mask,
               void *y, float *scores, ScalarType type, int64_t batch, int64_t heads,
               int64_t kv_heads, int64_t sequence, int64_t total, int64_t width,
               int64_t value_width, float scale, bool causal, bool heads_first,
               BroadcastLayout mask_layout) {
  int64_t rows = batch * heads * sequence, n = rows * total;
  if (!rows)
    return;
  if (UsesFusedAttention(total)) {
    DISPATCH((FusedAttentionKernel<<<static_cast<int>(std::min<int64_t>(rows, 4096)), kThreads,
                                     static_cast<size_t>(total) * sizeof(float)>>>(
        static_cast<const T *>(q), static_cast<const T *>(k), static_cast<const T *>(v), mask,
        bool_mask, static_cast<T *>(y), heads, kv_heads, rows, sequence, total, width, value_width,
        scale, causal, heads_first, mask_layout)));
    detail::Check(cudaGetLastError(), "Attention fused");
    return;
  }
  if (total) {
    DISPATCH((ScoresKernel<<<Blocks(n), kThreads>>>(
        static_cast<const T *>(q), static_cast<const T *>(k), mask, bool_mask, scores, n, heads,
        kv_heads, sequence, total, width, scale, causal, heads_first, mask_layout)));
    detail::Check(cudaGetLastError(), "Attention scores");
    SoftmaxKernel<<<static_cast<int>(std::min<int64_t>(rows, 4096)), kThreads>>>(scores, rows,
                                                                                 total);
    detail::Check(cudaGetLastError(), "Attention softmax");
  }
  DISPATCH((ValuesKernel<<<Blocks(rows * value_width), kThreads>>>(
      scores, static_cast<const T *>(v), static_cast<T *>(y), rows * value_width, heads, kv_heads,
      sequence, total, value_width, heads_first)));
  detail::Check(cudaGetLastError(), "Attention values");
}

} // namespace ml_cuda_compute
