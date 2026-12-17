// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/math/decoder_math.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunUnary(rt::RuntimeContext &ctx) {
  UnaryArity(1);
  const Tensor &x = Input(ctx, 0);
  const auto type = Type(x);
  using ml_cuda_compute::UnaryOp;
  const auto &op = node_->op_type();
  const UnaryOp kind = op == "Sqrt"  ? UnaryOp::Sqrt
                       : op == "Cos" ? UnaryOp::Cos
                       : op == "Sin" ? UnaryOp::Sin
                                     : UnaryOp::Neg;
  Tensor y = Output(ctx, 0, x.data_type, x.shape);
  ml_cuda_compute::Unary(x.device_data(), y.device_data(), type, x.element_count(), kind);
  Put(ctx, 0, std::move(y));
}

void TransformerKernel::RunReduction(rt::RuntimeContext &ctx) {
  const Tensor &x = Input(ctx, 0);
  const auto type = Type(x);
  const int64_t opset = ctx_.opset.version;
  if (node_->op_type() == "Softmax") {
    UnaryArity(1);
    const bool legacy = opset < 13;
    const size_t axis =
        Axis(rt::GetAttributeIntOrDefault(*node_, "axis", legacy ? 1 : -1), x.shape.size());
    Tensor y = Output(ctx, 0, x.data_type, x.shape);
    if (y.element_count()) {
      const auto outer = x.shape.product(0, axis, "Softmax outer");
      const auto width = x.shape.product(axis, legacy ? x.shape.size() : axis + 1, "Softmax width");
      const auto inner = legacy ? 1 : x.shape.product(axis + 1, x.shape.size(), "Softmax inner");
      ml_cuda_compute::Softmax(x.device_data(), y.device_data(), type, outer, width, inner);
    }
    Put(ctx, 0, std::move(y));
    return;
  }

  rt::RequireOutputCount(*node_, 1);
  std::vector<int64_t> axes;
  if (opset < 18) {
    rt::RequireInputCount(*node_, 1);
    auto attr = rt::GetAttributeIntsOrDefault(*node_, "axes", {});
    axes.assign(attr.begin(), attr.end());
  } else {
    Require(node_->input_size() <= 2, "ReduceMean expects at most two inputs.");
    if (const Tensor *a = rt::GetOptionalInput(*node_, 1, ctx))
      axes = Indices(*a, ctx, x.shape.size(), "ReduceMean axes must be an INT64 vector.");
  }
  if (axes.empty() && opset >= 18 &&
      rt::GetAttributeIntOrDefault(*node_, "noop_with_empty_axes", 0) != 0) {
    Put(ctx, 0, x.BorrowView());
    return;
  }
  const bool keepdims = rt::GetAttributeIntOrDefault(*node_, "keepdims", 1) != 0;
  bool reduce[Shape::kMaxRank]{};
  if (axes.empty())
    std::fill_n(reduce, x.shape.size(), true);
  for (int64_t a : axes) {
    const auto axis = Axis(a, x.shape.size());
    Require(!reduce[axis], "ReduceMean axes must be unique.");
    reduce[axis] = true;
  }
  Shape out, contracted;
  ml_cuda_compute::BroadcastLayout kept{}, reduced{};
  for (size_t d = 0; d < x.shape.size(); ++d) {
    auto &layout = reduce[d] ? reduced : kept;
    layout.dims[layout.rank] = x.shape[d];
    // No input offsets are used if the input is empty.
    layout.strides[layout.rank++] =
        x.element_count() ? x.shape.product(d + 1, x.shape.size(), "ReduceMean stride") : 0;
    if (reduce[d]) {
      contracted.push_back(x.shape[d]);
      if (keepdims)
        out.push_back(1);
    } else {
      out.push_back(x.shape[d]);
    }
  }
  Tensor y = Output(ctx, 0, x.data_type, out);
  if (y.element_count())
    ml_cuda_compute::ReduceMean(x.device_data(), y.device_data(), type, y.element_count(),
                                Count(contracted), kept, reduced);
  Put(ctx, 0, std::move(y));
}
} // namespace onnx_light_cuda::transformer
