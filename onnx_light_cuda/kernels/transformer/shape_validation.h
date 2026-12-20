// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cuda_compute/types.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace onnx_light_cuda::transformer {

inline void Require(bool condition, std::string_view message) {
  if (!condition)
    throw std::invalid_argument("onnx_light_cuda: " + std::string(message));
}

inline int64_t Axis(int64_t axis, size_t rank) {
  if (axis < 0)
    axis += static_cast<int64_t>(rank);
  Require(axis >= 0 && axis < static_cast<int64_t>(rank), "axis out of range.");
  return axis;
}

template <typename Shape> std::span<const int64_t> Dims(const Shape &shape) {
  return {shape.data(), shape.size()};
}

inline int64_t Count(std::span<const int64_t> shape) {
  bool empty = false;
  for (const auto dim : shape) {
    Require(dim >= 0, "negative tensor dimension.");
    empty |= dim == 0;
  }
  if (empty)
    return 0;
  int64_t count = 1;
  for (const auto dim : shape) {
    Require(dim <= std::numeric_limits<int64_t>::max() / count, "tensor shape is too large.");
    count *= dim;
  }
  return count;
}

inline size_t AddressableBytes(size_t bytes) {
  Require(bytes <= static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max()),
          "tensor byte size exceeds the addressable range.");
  return bytes;
}

inline size_t FixedWidthBytes(int64_t count, size_t width) {
  Require(count >= 0 && width > 0 &&
              static_cast<uint64_t>(count) <=
                  static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / width,
          "invalid or unaddressable tensor byte size.");
  return static_cast<size_t>(count) * width;
}

template <typename Shape> Shape Broadcast(const Shape &a, const Shape &b) {
  Shape out;
  out.assign(std::max(a.size(), b.size()), 1);
  for (size_t i = 0; i < out.size(); ++i) {
    int64_t da = i + a.size() < out.size() ? 1 : a[i + a.size() - out.size()];
    int64_t db = i + b.size() < out.size() ? 1 : b[i + b.size() - out.size()];
    Require(da >= 0 && db >= 0 && (da == db || da == 1 || db == 1),
            "incompatible broadcast dimensions.");
    out[i] = da == 1 ? db : da;
  }
  Count(Dims(out));
  return out;
}

inline ml_cuda_compute::BroadcastLayout Layout(std::span<const int64_t> input,
                                               std::span<const int64_t> output) {
  ml_cuda_compute::BroadcastLayout result;
  Require(input.size() <= output.size() && output.size() <= std::size(result.dims),
          "invalid broadcast rank.");
  const bool empty = Count(output) == 0;
  result.rank = static_cast<int>(output.size());
  int64_t stride = empty ? 0 : 1;
  for (size_t d = output.size(); d-- > 0;) {
    result.dims[d] = output[d];
    if (d + input.size() >= output.size()) {
      int64_t value = input[d + input.size() - output.size()];
      Require(value == 1 || value == output[d], "invalid broadcast shape.");
      result.strides[d] = value == 1 ? 0 : stride;
      stride *= value;
    }
  }
  return result;
}

template <typename Shape> Shape TileShape(Shape shape, std::span<const int64_t> repeats) {
  Require(repeats.size() == shape.size(), "Tile repeats must match the input rank.");
  for (size_t d = 0; d < shape.size(); ++d) {
    Require(shape[d] >= 0 && repeats[d] >= 0 &&
                (!shape[d] || repeats[d] <= std::numeric_limits<int64_t>::max() / shape[d]),
            "Tile repeats must be nonnegative and must not overflow the output shape.");
    shape[d] *= repeats[d];
  }
  Count(Dims(shape));
  return shape;
}

inline ml_cuda_compute::BroadcastLayout TransposeLayout(std::span<const int64_t> input,
                                                        std::span<const int64_t> perm) {
  ml_cuda_compute::BroadcastLayout layout;
  Require(perm.size() == input.size(), "Transpose perm rank mismatch.");
  Require(input.size() <= std::size(layout.dims), "Transpose rank is too large.");
  layout.rank = static_cast<int>(input.size());
  int64_t strides[std::size(layout.dims)]{};
  int64_t stride = Count(input) == 0 ? 0 : 1;
  for (size_t d = input.size(); d-- > 0;) {
    strides[d] = stride;
    stride *= input[d];
  }
  bool seen[std::size(layout.dims)]{};
  for (size_t d = 0; d < perm.size(); ++d) {
    const auto axis = perm[d];
    Require(axis >= 0 && axis < layout.rank && !seen[axis],
            "Transpose perm must be a permutation.");
    seen[axis] = true;
    layout.dims[d] = input[axis];
    layout.strides[d] = strides[axis];
  }
  return layout;
}

inline int64_t RangeCount(int64_t start, int64_t limit, int64_t delta) {
  Require(delta != 0, "Range delta must not be zero.");
  if ((delta > 0 && start >= limit) || (delta < 0 && start <= limit))
    return 0;
  const uint64_t distance =
      delta > 0 ? uint64_t(limit) - uint64_t(start) : uint64_t(start) - uint64_t(limit);
  const uint64_t step = delta > 0 ? uint64_t(delta) : uint64_t(0) - uint64_t(delta);
  const uint64_t count = 1 + (distance - 1) / step;
  Require(count <= uint64_t(std::numeric_limits<int64_t>::max()), "Range result is too large.");
  return static_cast<int64_t>(count);
}

} // namespace onnx_light_cuda::transformer
