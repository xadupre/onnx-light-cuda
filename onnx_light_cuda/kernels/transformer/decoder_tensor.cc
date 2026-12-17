// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/tensor/reindex.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunRange(rt::RuntimeContext &ctx) {
  UnaryArity(3);
  int64_t values[3];
  for (int i = 0; i < 3; ++i) {
    const Tensor &x = rt::GetInput(*node_, i, ctx);
    Require(x.data_type == DataType::INT64 && x.shape.empty(), "Range requires INT64 scalars.");
    ReadControl(x, ctx, &values[i], sizeof(int64_t));
  }
  const auto [start, limit, delta] = values;
  Require(delta != 0, "Range delta must not be zero.");
  uint64_t count = 0;
  if ((delta > 0 && start < limit) || (delta < 0 && start > limit)) {
    const uint64_t distance =
        delta > 0 ? uint64_t(limit) - uint64_t(start) : uint64_t(start) - uint64_t(limit);
    const uint64_t step = delta > 0 ? uint64_t(delta) : uint64_t(0) - uint64_t(delta);
    count = 1 + (distance - 1) / step;
  }
  Require(count <= uint64_t(std::numeric_limits<int64_t>::max()), "Range result is too large.");
  Tensor y = Output(ctx, 0, DataType::INT64, {static_cast<int64_t>(count)});
  ml_cuda_compute::Range(start, delta, static_cast<int64_t *>(y.device_data()), y.element_count());
  Put(ctx, 0, std::move(y));
}

void TransformerKernel::RunWhere(rt::RuntimeContext &ctx) {
  UnaryArity(3);
  const Tensor &condition = Input(ctx, 0), &x = Input(ctx, 1), &z = Input(ctx, 2);
  Require(condition.data_type == DataType::BOOL, "Where condition must be BOOL.");
  SameType(x, z);
  const auto bytes = rt::ElementSize(x.data_type);
  Shape shape = Broadcast(Broadcast(x.shape, z.shape), condition.shape);
  Tensor y = Output(ctx, 0, x.data_type, shape);
  if (y.element_count())
    ml_cuda_compute::Where(static_cast<const bool *>(condition.device_data()), x.device_data(),
                           z.device_data(), y.device_data(), bytes, y.element_count(),
                           Layout(condition.shape, shape), Layout(x.shape, shape),
                           Layout(z.shape, shape));
  Put(ctx, 0, std::move(y));
}

void TransformerKernel::RunTile(rt::RuntimeContext &ctx) {
  UnaryArity(2);
  const Tensor &x = Input(ctx, 0);
  const auto bytes = rt::ElementSize(x.data_type);
  auto repeats = Indices(rt::GetInput(*node_, 1, ctx), ctx, x.shape.size(),
                         "Tile repeats must be an INT64 vector matching the input rank.");
  Require(repeats.size() == x.shape.size(), "Tile repeats must match the input rank.");
  Shape shape = x.shape;
  for (size_t d = 0; d < shape.size(); ++d) {
    Require(repeats[d] >= 0 &&
                (!shape[d] || repeats[d] <= std::numeric_limits<int64_t>::max() / shape[d]),
            "Tile repeats must be nonnegative and must not overflow the output shape.");
    shape[d] *= repeats[d];
  }
  if (shape == x.shape) {
    Put(ctx, 0, x.BorrowView());
    return;
  }
  Tensor y = Output(ctx, 0, x.data_type, shape);
  if (y.element_count()) {
    ml_cuda_compute::BroadcastLayout output{};
    output.rank = static_cast<int>(shape.size());
    std::copy(shape.begin(), shape.end(), output.dims);
    ml_cuda_compute::Tile(x.device_data(), y.device_data(), bytes, y.element_count(), output,
                          Layout(x.shape, x.shape));
  }
  Put(ctx, 0, std::move(y));
}

void TransformerKernel::RunSlice(rt::RuntimeContext &ctx) {
  const Tensor &x = rt::GetInput(*node_, 0, ctx);
  const bool device = x.is_device_resident();
  if (device)
    Input(ctx, 0);
  else
    Require(x.data_type == DataType::INT64 && x.shape.size() == 1 &&
                x.size_bytes() == rt::PackedByteSize(x.data_type, Count(x.shape)),
            "Slice host input must be an INT64 shape vector.");
  rt::RequireOutputCount(*node_, 1);
  std::vector<int64_t> starts, ends, axes, steps;
  const auto rank = x.shape.size();
  if (ctx_.opset.version < 10) {
    rt::RequireInputCount(*node_, 1);
    const auto start_attr = rt::GetAttributeIntsOrDefault(*node_, "starts", {});
    const auto end_attr = rt::GetAttributeIntsOrDefault(*node_, "ends", {});
    const auto axis_attr = rt::GetAttributeIntsOrDefault(*node_, "axes", {});
    starts.assign(start_attr.begin(), start_attr.end());
    ends.assign(end_attr.begin(), end_attr.end());
    axes.assign(axis_attr.begin(), axis_attr.end());
  } else {
    Require(node_->input_size() >= 3 && node_->input_size() <= 5, "invalid Slice input count.");
    const auto read = [&](const Tensor &param) {
      return Indices(param, ctx, rank, "Slice indices must be INT32 or INT64 vectors.", true);
    };
    starts = read(rt::GetInput(*node_, 1, ctx));
    ends = read(rt::GetInput(*node_, 2, ctx));
    if (const Tensor *a = rt::GetOptionalInput(*node_, 3, ctx)) {
      axes = read(*a);
      Require(axes.size() == starts.size(), "Slice axes must match starts.");
    }
    if (const Tensor *s = rt::GetOptionalInput(*node_, 4, ctx)) {
      steps = read(*s);
      Require(steps.size() == starts.size(), "Slice steps must match starts.");
    }
  }
  Require(starts.size() <= rank && starts.size() == ends.size() &&
              (axes.empty() || axes.size() == starts.size()),
          "invalid Slice index lengths.");
  Shape shape = x.shape;
  int64_t offsets[Shape::kMaxRank]{}, increments[Shape::kMaxRank]{};
  bool seen[Shape::kMaxRank]{};
  std::fill_n(increments, rank, int64_t(1));
  for (size_t i = 0; i < starts.size(); ++i) {
    const size_t a = axes.empty() ? i : Axis(axes[i], rank);
    const int64_t dim = x.shape[a], step = steps.empty() ? 1 : steps[i];
    Require(!seen[a] && step != 0, "Slice axes must be unique and steps must be nonzero.");
    seen[a] = true;
    if (!dim)
      continue;
    const int64_t start = starts[i] < 0 ? starts[i] + dim : starts[i];
    const int64_t end = ends[i] < 0 ? ends[i] + dim : ends[i];
    const int64_t first = std::clamp(start, int64_t(0), step > 0 ? dim : dim - 1);
    const int64_t last =
        std::clamp(end, step > 0 ? int64_t(0) : int64_t(-1), step > 0 ? dim : dim - 1);
    const int64_t distance = step > 0 ? last - first : first - last;
    const uint64_t stride = step > 0 ? uint64_t(step) : uint64_t(0) - uint64_t(step);
    shape[a] = distance > 0 ? 1 + static_cast<int64_t>(uint64_t(distance - 1) / stride) : 0;
    offsets[a] = first;
    increments[a] = step;
  }
  const auto bytes = rt::ElementSize(x.data_type);
  Tensor y = device ? Output(ctx, 0, x.data_type, shape)
                    : rt::MakeOutputTensor(x.data_type, shape,
                                           rt::PackedByteSize(x.data_type, Count(shape)), nullptr);
  if (y.element_count()) {
    ml_cuda_compute::BroadcastLayout layout{};
    layout.rank = static_cast<int>(rank);
    int64_t base = 0;
    for (size_t d = 0; d < rank; ++d) {
      auto stride = x.shape.product(d + 1, rank, "Slice stride");
      base += offsets[d] * stride;
      layout.dims[d] = shape[d];
      layout.strides[d] = shape[d] > 1 ? increments[d] * stride : 0;
    }
    if (device)
      ml_cuda_compute::Reindex(x.device_data(), y.device_data(), bytes, y.element_count(), layout,
                               base);
    else
      for (int64_t i = 0; i < y.element_count(); ++i)
        std::memcpy(y.mutable_bytes() + i * bytes,
                    x.bytes() + (base + i * layout.strides[0]) * bytes, bytes);
  }
  Put(ctx, 0, std::move(y));
}
} // namespace onnx_light_cuda::transformer
