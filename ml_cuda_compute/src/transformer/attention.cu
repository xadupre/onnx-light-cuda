// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/transformer/attention.h"

#include <cstdint>
#include <mma.h>

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {
constexpr int kHeadWidth = 128;
constexpr int kHeadVectors = kHeadWidth * sizeof(__half) / sizeof(uint4);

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

__global__ void AppendDecodeKernel(const uint4 *past, const uint4 *current, uint4 *present,
                                   int64_t past_vectors, int64_t tiles_per_head, int64_t tiles) {
  const int64_t present_vectors = past_vectors + kHeadVectors;
  for (int64_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const int64_t head = tile / tiles_per_head;
    const int64_t offset = (tile % tiles_per_head) * blockDim.x + threadIdx.x;
    if (offset >= present_vectors)
      continue;
    if (offset < past_vectors)
      present[head * present_vectors + offset] = past[head * past_vectors + offset];
    else
      present[head * present_vectors + offset] =
          current[head * kHeadVectors + offset - past_vectors];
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
    // The mask layout follows the scores, whose last dimension is total: the row
    // offset is computed once and keys advance by the last stride.
    const int last = mask_layout.rank - 1;
    const bool row_mask = last >= 0 && mask_layout.dims[last] == total;
    const int64_t mask_row = row_mask ? Offset(row * total, mask_layout) : 0;
    const int64_t mask_step = row_mask ? mask_layout.strides[last] : 0;
    for (int64_t t = threadIdx.x; t < total; t += blockDim.x) {
      if (causal && t > s + total - sequence) {
        scores[t] = -INFINITY;
        continue;
      }
      float dot = 0.f;
      const int64_t k_row = (b * kv_heads + kv_head) * total + t;
#pragma unroll 8
      for (int64_t d = 0; d < width; ++d)
        dot += Read(q, q_row * width + d) * Read(k, k_row * width + d);
      dot *= scale;
      if (mask) {
        const int64_t mi =
            row_mask ? mask_row + t * mask_step : Offset(row * total + t, mask_layout);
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
    const int64_t output_row =
        heads_first ? (b * heads + h) * sequence + s : (b * sequence + s) * heads + h;
    const int64_t value_base = (b * kv_heads + kv_head) * total * value_width;
    if (value_width <= blockDim.x) {
      // Split the keys between thread groups so narrow heads still use the whole block.
      const int64_t groups = blockDim.x / value_width;
      const int64_t group = threadIdx.x / value_width, d = threadIdx.x % value_width;
      float value = 0.f;
      if (group < groups && sum != 0.f) {
#pragma unroll 8
        for (int64_t t = group; t < total; t += groups)
          value += scores[t] * Read(v, value_base + t * value_width + d);
      }
      partial[threadIdx.x] = value;
      __syncthreads();
      if (threadIdx.x < value_width) {
        float reduced = 0.f;
        for (int64_t g = 0; g < groups; ++g)
          reduced += partial[g * value_width + threadIdx.x];
        y[output_row * value_width + threadIdx.x] = Write<T>(reduced);
      }
    } else {
      for (int64_t d = threadIdx.x; d < value_width; d += blockDim.x) {
        float value = 0.f;
        if (sum != 0.f) {
          for (int64_t t = 0; t < total; ++t)
            value += scores[t] * Read(v, value_base + t * value_width + d);
        }
        y[output_row * value_width + d] = Write<T>(value);
      }
    }
    __syncthreads();
  }
}

// One warp per query row keeps an online softmax in registers: no score storage
// and no block barriers, which suits long prefills with narrow heads.
constexpr int kWarpAttentionMinRows = 256;
constexpr int kWarpAttentionWarps = 8;

template <typename T, int W, bool kVector>
__device__ __forceinline__ void LoadHeadRow(const T *row, float (&out)[W]) {
  if constexpr (kVector && std::is_same_v<T, __half> && W % 8 == 0) {
#pragma unroll
    for (int i = 0; i < W / 8; ++i) {
      const uint4 packed = reinterpret_cast<const uint4 *>(row)[i];
      const __half2 *pairs = reinterpret_cast<const __half2 *>(&packed);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 pair = __half22float2(pairs[j]);
        out[8 * i + 2 * j] = pair.x;
        out[8 * i + 2 * j + 1] = pair.y;
      }
    }
  } else {
#pragma unroll
    for (int d = 0; d < W; ++d)
      out[d] = Read(row, d);
  }
}

template <typename T, int W, bool kVector>
__global__ void WarpAttentionKernel(const T *q, const T *k, const T *v, const void *mask,
                                    bool bool_mask, T *y, int64_t heads, int64_t kv_heads,
                                    int64_t rows, int64_t sequence, int64_t total, float scale,
                                    bool causal, bool heads_first, BroadcastLayout mask_layout) {
  const int lane = threadIdx.x % 32;
  const int64_t warps = int64_t(gridDim.x) * (blockDim.x / 32);
  for (int64_t row = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32; row < rows;
       row += warps) {
    const int64_t b = row / (heads * sequence);
    const int64_t h = (row / sequence) % heads;
    const int64_t s = row % sequence;
    const int64_t q_row =
        heads_first ? (b * heads + h) * sequence + s : (b * sequence + s) * heads + h;
    const int64_t kv_base = (b * kv_heads + h / (heads / kv_heads)) * total * W;
    const int last = mask_layout.rank - 1;
    const bool row_mask = last >= 0 && mask_layout.dims[last] == total;
    const int64_t mask_row = row_mask ? Offset(row * total, mask_layout) : 0;
    const int64_t mask_step = row_mask ? mask_layout.strides[last] : 0;
    const int64_t visible = causal ? s + total - sequence + 1 : total;
    float query[W], acc[W];
#pragma unroll
    for (int d = 0; d < W; ++d) {
      query[d] = Read(q, q_row * W + d) * scale;
      acc[d] = 0.f;
    }
    float largest = -INFINITY, sum = 0.f;
    for (int64_t t = lane; t < visible; t += 32) {
      float key[W], value[W];
      LoadHeadRow<T, W, kVector>(k + kv_base + t * W, key);
      LoadHeadRow<T, W, kVector>(v + kv_base + t * W, value);
      float score = 0.f;
#pragma unroll
      for (int d = 0; d < W; ++d)
        score += query[d] * key[d];
      if (mask) {
        const int64_t mi =
            row_mask ? mask_row + t * mask_step : Offset(row * total + t, mask_layout);
        score += bool_mask ? (static_cast<const bool *>(mask)[mi] ? 0.f : -INFINITY)
                           : Read(static_cast<const T *>(mask), mi);
      }
      if (score == -INFINITY)
        continue;
      float probability = 1.f;
      if (score > largest) {
        // Rescales the running sums only when the maximum changes.
        const float correction = expf(largest - score);
        largest = score;
        sum *= correction;
#pragma unroll
        for (int d = 0; d < W; ++d)
          acc[d] *= correction;
      } else {
        probability = expf(score - largest);
      }
      sum += probability;
#pragma unroll
      for (int d = 0; d < W; ++d)
        acc[d] += probability * value[d];
    }
#pragma unroll
    for (int offset = 16; offset; offset /= 2) {
      const float other_largest = __shfl_xor_sync(0xffffffff, largest, offset);
      const float other_sum = __shfl_xor_sync(0xffffffff, sum, offset);
      const float updated = fmaxf(largest, other_largest);
      const float mine = updated == -INFINITY ? 0.f : expf(largest - updated);
      const float theirs = updated == -INFINITY ? 0.f : expf(other_largest - updated);
      largest = updated;
      sum = sum * mine + other_sum * theirs;
#pragma unroll
      for (int d = 0; d < W; ++d)
        acc[d] = acc[d] * mine + __shfl_xor_sync(0xffffffff, acc[d], offset) * theirs;
    }
    const int64_t output_row =
        heads_first ? (b * heads + h) * sequence + s : (b * sequence + s) * heads + h;
#pragma unroll
    for (int d = 0; d < W; ++d) {
      if (d % 32 == lane)
        y[output_row * W + d] = Write<T>(sum > 0.f ? acc[d] / sum : 0.f);
    }
  }
}

template <int W>
bool LaunchWarpAttention(const void *q, const void *k, const void *v, const void *mask,
                         bool bool_mask, void *y, ScalarType type, int64_t heads, int64_t kv_heads,
                         int64_t rows, int64_t sequence, int64_t total, float scale, bool causal,
                         bool heads_first, BroadcastLayout mask_layout) {
  const int blocks = static_cast<int>(
      std::min<int64_t>((rows + kWarpAttentionWarps - 1) / kWarpAttentionWarps, 4096));
  const bool vector = ((reinterpret_cast<std::uintptr_t>(k) | reinterpret_cast<std::uintptr_t>(v)) %
                       alignof(uint4)) == 0;
  if (vector) {
    DISPATCH((WarpAttentionKernel<T, W, true><<<blocks, kWarpAttentionWarps * 32>>>(
        static_cast<const T *>(q), static_cast<const T *>(k), static_cast<const T *>(v), mask,
        bool_mask, static_cast<T *>(y), heads, kv_heads, rows, sequence, total, scale, causal,
        heads_first, mask_layout)));
  } else {
    DISPATCH((WarpAttentionKernel<T, W, false><<<blocks, kWarpAttentionWarps * 32>>>(
        static_cast<const T *>(q), static_cast<const T *>(k), static_cast<const T *>(v), mask,
        bool_mask, static_cast<T *>(y), heads, kv_heads, rows, sequence, total, scale, causal,
        heads_first, mask_layout)));
  }
  detail::Check(cudaGetLastError(), "Attention warp rows");
  return true;
}

bool WarpAttention(const void *q, const void *k, const void *v, const void *mask, bool bool_mask,
                   void *y, ScalarType type, int64_t heads, int64_t kv_heads, int64_t rows,
                   int64_t sequence, int64_t total, int64_t width, int64_t value_width, float scale,
                   bool causal, bool heads_first, BroadcastLayout mask_layout) {
  if (rows < kWarpAttentionMinRows || width != value_width)
    return false;
  switch (width) {
  case 8:
    return LaunchWarpAttention<8>(q, k, v, mask, bool_mask, y, type, heads, kv_heads, rows,
                                  sequence, total, scale, causal, heads_first, mask_layout);
  case 16:
    return LaunchWarpAttention<16>(q, k, v, mask, bool_mask, y, type, heads, kv_heads, rows,
                                   sequence, total, scale, causal, heads_first, mask_layout);
  case 32:
    return LaunchWarpAttention<32>(q, k, v, mask, bool_mask, y, type, heads, kv_heads, rows,
                                   sequence, total, scale, causal, heads_first, mask_layout);
  default:
    return false;
  }
}

constexpr int kMma = 16;
constexpr int kTileThreads = kHeadWidth;
constexpr int kTileWarps = kTileThreads / 32;
constexpr int kKeyTile = kMma * kTileWarps;
constexpr int kLanesPerRow = kTileThreads / kMma;
// Skew shared rows by one vector so neighboring WMMA rows start in different banks.
constexpr int kSharedHeadStride = kHeadWidth + sizeof(uint4) / sizeof(__half);
constexpr int kSharedHeadVectors = kSharedHeadStride * sizeof(__half) / sizeof(uint4);
constexpr int kSharedProbabilityStride = kKeyTile + sizeof(uint4) / sizeof(__half);
constexpr int kSharedScratchStride = kHeadWidth + sizeof(uint4) / sizeof(float);
constexpr int kMinPairedPrefillQueries = 512;
constexpr int kDecodeKeys = 128;
constexpr int kMinSplitDecodeKeys = 1024;
constexpr int kDecodePartialFloats = kHeadWidth + 2;

bool UsesTiledAttention(ScalarType type, int64_t sequence, int64_t width, int64_t value_width) {
  return type == ScalarType::Float16 && sequence >= kMma && width == kHeadWidth &&
         value_width == kHeadWidth;
}

bool UsesSplitDecode(ScalarType type, int64_t sequence, int64_t total, int64_t width,
                     int64_t value_width) {
  return type == ScalarType::Float16 && sequence == 1 && total >= kMinSplitDecodeKeys &&
         width == kHeadWidth && value_width == kHeadWidth;
}

int64_t DecodeSplits(int64_t total) { return 1 + (total - 1) / kDecodeKeys; }

__device__ float WarpSum(float value) {
  for (int delta = warpSize / 2; delta; delta /= 2)
    value += __shfl_xor_sync(0xffffffff, value, delta);
  return value;
}

__device__ float WarpMax(float value) {
  for (int delta = warpSize / 2; delta; delta /= 2)
    value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, delta));
  return value;
}

template <bool Masked>
__global__ void SplitDecodeKernel(const __half *q, const __half *k, const __half *v,
                                  const void *mask, bool bool_mask, float *workspace, int64_t heads,
                                  int64_t kv_heads, int64_t rows, int64_t total, int64_t splits,
                                  float scale, BroadcastLayout mask_layout) {
  __shared__ float query[kHeadWidth], scores[kDecodeKeys];
  __shared__ float maximum, denominator;
  const int d = threadIdx.x, lane = d % warpSize, warp = d / warpSize;
  // Within a key tile, only the mask's last coordinate changes.
  const int mask_axis = mask_layout.rank - 1;
  const bool linear_mask = mask_axis < 0 || mask_layout.dims[mask_axis] == total;
  const int64_t mask_stride = mask_axis < 0 ? 0 : mask_layout.strides[mask_axis];
  for (int64_t block = blockIdx.x; block < rows * splits; block += gridDim.x) {
    const int64_t row = block / splits;
    const int64_t start = (block % splits) * kDecodeKeys;
    const int count = static_cast<int>(min(int64_t{kDecodeKeys}, total - start));
    const int64_t kv_row = row / (heads / kv_heads) * total + start;
    const int64_t mask_start = row * total + start;
    const int64_t mask_base = Masked && linear_mask ? Offset(mask_start, mask_layout) : 0;
    query[d] = __half2float(q[row * kHeadWidth + d]);
    __syncthreads();

    for (int t = warp; t < count; t += kHeadWidth / warpSize) {
      float dot = 0.f;
      for (int i = lane; i < kHeadWidth; i += warpSize)
        dot += query[i] * __half2float(k[(kv_row + t) * kHeadWidth + i]);
      dot = WarpSum(dot);
      if (lane == 0) {
        float score = dot * scale;
        if constexpr (Masked) {
          const int64_t mi =
              linear_mask ? mask_base + t * mask_stride : Offset(mask_start + t, mask_layout);
          score += bool_mask ? (static_cast<const bool *>(mask)[mi] ? 0.f : -INFINITY)
                             : __half2float(static_cast<const __half *>(mask)[mi]);
        }
        scores[t] = score;
      }
    }
    __syncthreads();

    if (warp == 0) {
      float largest = -INFINITY;
      for (int t = lane; t < count; t += warpSize)
        largest = fmaxf(largest, scores[t]);
      largest = WarpMax(largest);
      float sum = 0.f;
      for (int t = lane; t < count; t += warpSize) {
        const float p = largest == -INFINITY ? 0.f : expf(scores[t] - largest);
        scores[t] = p;
        sum += p;
      }
      sum = WarpSum(sum);
      if (lane == 0) {
        maximum = largest;
        denominator = sum;
      }
    }
    __syncthreads();

    float *partial = workspace + block * kDecodePartialFloats;
    float value = 0.f;
    if (denominator != 0.f) {
      for (int t = 0; t < count; ++t)
        value += scores[t] * __half2float(v[(kv_row + t) * kHeadWidth + d]);
    }
    partial[d] = value;
    if (d == 0) {
      // Merge the value sum and softmax denominator using the same tile-local maximum.
      partial[kHeadWidth] = maximum;
      partial[kHeadWidth + 1] = denominator;
    }
    __syncthreads();
  }
}

__global__ void MergeDecodeKernel(const float *workspace, __half *y, int64_t rows, int64_t splits) {
  __shared__ float maximum, denominator;
  const int d = threadIdx.x;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float *partials = workspace + row * splits * kDecodePartialFloats;
    if (d < warpSize) {
      float largest = -INFINITY;
      for (int64_t split = d; split < splits; split += warpSize)
        largest = fmaxf(largest, partials[split * kDecodePartialFloats + kHeadWidth]);
      largest = WarpMax(largest);
      float sum = 0.f;
      if (largest != -INFINITY) {
        for (int64_t split = d; split < splits; split += warpSize) {
          const float *partial = partials + split * kDecodePartialFloats;
          sum += expf(partial[kHeadWidth] - largest) * partial[kHeadWidth + 1];
        }
      }
      sum = WarpSum(sum);
      if (d == 0) {
        maximum = largest;
        denominator = sum;
      }
    }
    __syncthreads();

    float value = 0.f;
    if (denominator != 0.f) {
      for (int64_t split = 0; split < splits; ++split) {
        const float *partial = partials + split * kDecodePartialFloats;
        value += expf(partial[kHeadWidth] - maximum) * partial[d];
      }
      value /= denominator;
    }
    y[row * kHeadWidth + d] = __float2half(value);
    __syncthreads();
  }
}

template <int HeadsPerBlock>
__device__ void LoadPrefillTile(const __half *input, __half *tile, int64_t head_start,
                                int64_t key_start, int64_t total) {
  if constexpr (HeadsPerBlock > 1) {
    const auto *source = reinterpret_cast<const uint4 *>(input);
    auto *destination = reinterpret_cast<uint4 *>(tile);
    for (int i = threadIdx.x; i < kKeyTile * kHeadVectors; i += blockDim.x) {
      const int64_t key_pos = key_start + i / kHeadVectors;
      const int col = i % kHeadVectors;
      destination[i / kHeadVectors * kSharedHeadVectors + col] =
          key_pos < total ? source[(head_start + key_pos) * kHeadVectors + col] : uint4{};
    }
  } else {
    for (int t = 0; t < kKeyTile; ++t) {
      const int64_t key_pos = key_start + t;
      tile[t * kSharedHeadStride + threadIdx.x] =
          key_pos < total ? input[(head_start + key_pos) * kHeadWidth + threadIdx.x]
                          : __float2half(0);
    }
  }
}

template <int HeadsPerBlock>
__global__ void TiledPrefillKernel(const __half *q, const __half *k, const __half *v,
                                   const void *mask, bool bool_mask, __half *y, int64_t heads,
                                   int64_t kv_heads, int64_t tiles, int64_t sequence, int64_t total,
                                   float scale, bool causal, bool heads_first,
                                   BroadcastLayout mask_layout) {
  using namespace nvcuda::wmma;
  __shared__ __align__(32) __half queries[HeadsPerBlock][kMma][kSharedHeadStride];
  __shared__ __align__(32) __half key_or_value[kKeyTile * kSharedHeadStride];
  __shared__ __align__(32) __half head_probabilities[HeadsPerBlock][kMma][kSharedProbabilityStride];
  // The QK scores are no longer needed when the PV output tile is stored.
  __shared__ __align__(32) float head_scratch[HeadsPerBlock][kMma][kSharedScratchStride];
  __shared__ float head_rescale[HeadsPerBlock][kMma], head_denominator[HeadsPerBlock][kMma];

  const int head_index = threadIdx.x / kTileThreads;
  const int column = threadIdx.x % kTileThreads;
  const int warp = column / warpSize;
  const int row = column / kLanesPerRow;
  const int lane = column % kLanesPerRow;
  auto &query = queries[head_index];
  auto &probabilities = head_probabilities[head_index];
  auto &scratch = head_scratch[head_index];
  auto &rescale = head_rescale[head_index];
  auto &denominator = head_denominator[head_index];
  const int64_t query_tiles = (sequence + kMma - 1) / kMma;
  const int mask_axis = mask_layout.rank - 1;
  const bool linear_mask = mask_axis < 0 || mask_layout.dims[mask_axis] == total;
  const int64_t mask_stride = mask_axis < 0 ? 0 : mask_layout.strides[mask_axis];

  for (int64_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const int64_t bh = tile / query_tiles * HeadsPerBlock + head_index;
    const int64_t b = bh / heads, h = bh % heads;
    const int64_t q_start = (tile % query_tiles) * kMma;
    const int64_t kv_head = b * kv_heads + h / (heads / kv_heads);
    const int64_t head_start = kv_head * total;
    for (int r = 0; r < kMma; ++r) {
      const int64_t s = q_start + r;
      const int64_t q_row = heads_first ? bh * sequence + s : (b * sequence + s) * heads + h;
      query[r][column] = s < sequence ? q[q_row * kHeadWidth + column] : __float2half(0);
    }

    float output[kMma] = {};
    float running_max = -INFINITY, running_sum = 0;
    const int64_t s = q_start + row;
    const int64_t mask_row = (bh * sequence + s) * total;
    const int64_t mask_base =
        mask && linear_mask && total > 0 && s < sequence ? Offset(mask_row, mask_layout) : 0;
    const int64_t key_limit = causal ? min(total, q_start + kMma + total - sequence) : total;
    for (int64_t key_start = 0; key_start < key_limit; key_start += kKeyTile) {
      LoadPrefillTile<HeadsPerBlock>(k, key_or_value, head_start, key_start, total);
      __syncthreads();

      fragment<accumulator, kMma, kMma, kMma, float> qk;
      fill_fragment(qk, 0.f);
      for (int d = 0; d < kHeadWidth; d += kMma) {
        fragment<matrix_a, kMma, kMma, kMma, __half, row_major> q_tile;
        fragment<matrix_b, kMma, kMma, kMma, __half, col_major> k_tile;
        load_matrix_sync(q_tile, &query[0][d], kSharedHeadStride);
        load_matrix_sync(k_tile, key_or_value + warp * kMma * kSharedHeadStride + d,
                         kSharedHeadStride);
        mma_sync(qk, q_tile, k_tile, qk);
      }
      store_matrix_sync(&scratch[0][warp * kMma], qk, kSharedScratchStride, mem_row_major);
      __syncthreads();

      float tile_max = -INFINITY;
      for (int t = lane; t < kKeyTile; t += kLanesPerRow) {
        const int64_t key_pos = key_start + t;
        float score = -INFINITY;
        if (s < sequence && key_pos < total && (!causal || key_pos <= s + total - sequence)) {
          score = scratch[row][t] * scale;
          if (mask) {
            const int64_t mi = linear_mask ? mask_base + key_pos * mask_stride
                                           : Offset(mask_row + key_pos, mask_layout);
            score += bool_mask ? (static_cast<const bool *>(mask)[mi] ? 0.f : -INFINITY)
                               : __half2float(static_cast<const __half *>(mask)[mi]);
          }
        }
        scratch[row][t] = score;
        tile_max = fmaxf(tile_max, score);
      }
      for (int stride = kLanesPerRow / 2; stride; stride /= 2)
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, stride, kLanesPerRow));

      // Merge the tile's unnormalized probabilities with the running softmax.
      const float next_max = fmaxf(running_max, tile_max);
      const float alpha = running_max == -INFINITY ? 0.f : expf(running_max - next_max);
      float tile_sum = 0;
      for (int t = lane; t < kKeyTile; t += kLanesPerRow) {
        const float p = next_max == -INFINITY ? 0.f : expf(scratch[row][t] - next_max);
        probabilities[row][t] = __float2half(p);
        tile_sum += p;
      }
      for (int stride = kLanesPerRow / 2; stride; stride /= 2)
        tile_sum += __shfl_xor_sync(0xffffffff, tile_sum, stride, kLanesPerRow);
      running_sum = running_sum * alpha + tile_sum;
      running_max = next_max;
      if (lane == 0)
        rescale[row] = alpha;

      LoadPrefillTile<HeadsPerBlock>(v, key_or_value, head_start, key_start, total);
      __syncthreads();

      constexpr int kValuesPerWarp = kHeadWidth / kTileWarps;
      for (int d = warp * kValuesPerWarp; d < (warp + 1) * kValuesPerWarp; d += kMma) {
        fragment<accumulator, kMma, kMma, kMma, float> pv;
        fill_fragment(pv, 0.f);
        for (int t = 0; t < kKeyTile; t += kMma) {
          fragment<matrix_a, kMma, kMma, kMma, __half, row_major> p_tile;
          fragment<matrix_b, kMma, kMma, kMma, __half, row_major> v_tile;
          load_matrix_sync(p_tile, &probabilities[0][t], kSharedProbabilityStride);
          load_matrix_sync(v_tile, key_or_value + t * kSharedHeadStride + d, kSharedHeadStride);
          mma_sync(pv, p_tile, v_tile, pv);
        }
        store_matrix_sync(&scratch[0][d], pv, kSharedScratchStride, mem_row_major);
      }
      __syncthreads();
      for (int r = 0; r < kMma; ++r)
        output[r] = output[r] * rescale[r] + scratch[r][column];
      __syncthreads();
    }

    if (lane == 0)
      denominator[row] = running_sum;
    __syncthreads();
    for (int r = 0; r < kMma && q_start + r < sequence; ++r) {
      const int64_t s = q_start + r;
      const int64_t y_row = heads_first ? bh * sequence + s : (b * sequence + s) * heads + h;
      y[y_row * kHeadWidth + column] =
          __float2half(denominator[r] == 0.f ? 0.f : output[r] / denominator[r]);
    }
    __syncthreads();
  }
}

} // namespace

bool AttentionNeedsScores(ScalarType type, int64_t sequence, int64_t total, int64_t width,
                          int64_t value_width) {
  return !UsesFusedAttention(total) && !UsesTiledAttention(type, sequence, width, value_width) &&
         !UsesSplitDecode(type, sequence, total, width, value_width);
}

int64_t DecodeWorkspaceFloatsPerRow(ScalarType type, int64_t sequence, int64_t total, int64_t width,
                                    int64_t value_width) {
  if (!UsesSplitDecode(type, sequence, total, width, value_width))
    return 0;
  return DecodeSplits(total) * kDecodePartialFloats;
}

void AppendKV(const void *past, const void *current, void *present, ScalarType type, int64_t batch,
              int64_t heads, int64_t past_length, int64_t sequence, int64_t width,
              bool heads_first) {
  int64_t n = batch * heads * (past_length + sequence) * width;
  if (!n)
    return;
  const auto addresses = reinterpret_cast<std::uintptr_t>(past) |
                         reinterpret_cast<std::uintptr_t>(current) |
                         reinterpret_cast<std::uintptr_t>(present);
  if (type == ScalarType::Float16 && sequence == 1 && width == kHeadWidth &&
      past_length >= kMinSplitDecodeKeys - 1 && addresses % alignof(uint4) == 0) {
    // Both current layouts reduce to contiguous head rows for a single token.
    const int64_t past_vectors = past_length * kHeadVectors;
    const int64_t tiles_per_head = 1 + (past_vectors + kHeadVectors - 1) / kThreads;
    const int64_t tiles = batch * heads * tiles_per_head;
    AppendDecodeKernel<<<static_cast<int>(std::min<int64_t>(tiles, 4096)), kThreads>>>(
        static_cast<const uint4 *>(past), static_cast<const uint4 *>(current),
        static_cast<uint4 *>(present), past_vectors, tiles_per_head, tiles);
    detail::Check(cudaGetLastError(), "AppendKV decode");
    return;
  }
  DISPATCH((AppendKernel<<<Blocks(n), kThreads>>>(
      static_cast<const T *>(past), static_cast<const T *>(current), static_cast<T *>(present), n,
      heads, past_length, sequence, width, heads_first)));
  detail::Check(cudaGetLastError(), "AppendKV");
}

void Attention(const void *q, const void *k, const void *v, const void *mask, bool bool_mask,
               void *y, float *workspace, ScalarType type, int64_t batch, int64_t heads,
               int64_t kv_heads, int64_t sequence, int64_t total, int64_t width,
               int64_t value_width, float scale, bool causal, bool heads_first,
               BroadcastLayout mask_layout) {
  int64_t rows = batch * heads * sequence, n = rows * total;
  if (!rows)
    return;
  if (UsesSplitDecode(type, sequence, total, width, value_width)) {
    // The single query is last in the causal window, so all keys precede or equal it.
    const int64_t splits = DecodeSplits(total);
    const int blocks = static_cast<int>(std::min<int64_t>(rows * splits, 4096));
    const auto *query = static_cast<const __half *>(q);
    const auto *keys = static_cast<const __half *>(k);
    const auto *values = static_cast<const __half *>(v);
    if (mask)
      SplitDecodeKernel<true><<<blocks, kHeadWidth>>>(query, keys, values, mask, bool_mask,
                                                      workspace, heads, kv_heads, rows, total,
                                                      splits, scale, mask_layout);
    else
      SplitDecodeKernel<false><<<blocks, kHeadWidth>>>(query, keys, values, nullptr, false,
                                                       workspace, heads, kv_heads, rows, total,
                                                       splits, scale, BroadcastLayout{});
    detail::Check(cudaGetLastError(), "Attention split decode");
    MergeDecodeKernel<<<static_cast<int>(std::min<int64_t>(rows, 4096)), kHeadWidth>>>(
        workspace, static_cast<__half *>(y), rows, splits);
    detail::Check(cudaGetLastError(), "Attention merge decode");
    return;
  }
  if (UsesTiledAttention(type, sequence, width, value_width)) {
    const int64_t tiles = batch * heads * ((sequence + kMma - 1) / kMma);
    const auto *query = static_cast<const __half *>(q);
    const auto *keys = static_cast<const __half *>(k);
    const auto *values = static_cast<const __half *>(v);
    auto *output = static_cast<__half *>(y);
    const auto kv_addresses =
        reinterpret_cast<std::uintptr_t>(k) | reinterpret_cast<std::uintptr_t>(v);
    if (sequence >= kMinPairedPrefillQueries && (heads / kv_heads) % 2 == 0 &&
        kv_addresses % alignof(uint4) == 0) {
      // Neighboring pairs belong to the same GQA group and can share K/V tiles.
      const int64_t paired_tiles = tiles / 2;
      TiledPrefillKernel<2>
          <<<static_cast<int>(std::min<int64_t>(paired_tiles, 4096)), 2 * kTileThreads>>>(
              query, keys, values, mask, bool_mask, output, heads, kv_heads, paired_tiles, sequence,
              total, scale, causal, heads_first, mask_layout);
    } else {
      TiledPrefillKernel<1><<<static_cast<int>(std::min<int64_t>(tiles, 4096)), kTileThreads>>>(
          query, keys, values, mask, bool_mask, output, heads, kv_heads, tiles, sequence, total,
          scale, causal, heads_first, mask_layout);
    }
    detail::Check(cudaGetLastError(), "Attention tiled prefill");
    return;
  }
  if (UsesFusedAttention(total)) {
    if (WarpAttention(q, k, v, mask, bool_mask, y, type, heads, kv_heads, rows, sequence, total,
                      width, value_width, scale, causal, heads_first, mask_layout))
      return;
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
        static_cast<const T *>(q), static_cast<const T *>(k), mask, bool_mask, workspace, n, heads,
        kv_heads, sequence, total, width, scale, causal, heads_first, mask_layout)));
    detail::Check(cudaGetLastError(), "Attention scores");
    SoftmaxKernel<<<static_cast<int>(std::min<int64_t>(rows, 4096)), kThreads>>>(workspace, rows,
                                                                                 total);
    detail::Check(cudaGetLastError(), "Attention softmax");
  }
  DISPATCH((ValuesKernel<<<Blocks(rows * value_width), kThreads>>>(
      workspace, static_cast<const T *>(v), static_cast<T *>(y), rows * value_width, heads,
      kv_heads, sequence, total, value_width, heads_first)));
  detail::Check(cudaGetLastError(), "Attention values");
}

} // namespace ml_cuda_compute
