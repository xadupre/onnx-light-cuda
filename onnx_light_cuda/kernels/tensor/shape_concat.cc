// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/tensor/reindex.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunConcat(rt::RuntimeContext &ctx) {
  rt::RequireMinInputCount(*node_, 1);
  rt::RequireOutputCount(*node_, 1);
  const Tensor &first = rt::GetInput(*node_, 0, ctx);
  const bool device = first.is_device_resident();
  const size_t axis = Axis(rt::GetAttributeIntOrDefault(*node_, "axis", 0), first.shape.size());
  Shape shape = first.shape;
  shape[axis] = 0;
  std::vector<const Tensor *> inputs;
  for (int i = 0; i < node_->input_size(); ++i) {
    const Tensor &x = device ? Input(ctx, i) : rt::GetInput(*node_, i, ctx);
    if (!device)
      Require(!x.is_device_resident() && x.data_type == DataType::INT64 && x.shape.size() == 1 &&
                  x.size_bytes() == rt::PackedByteSize(x.data_type, Count(x.shape)),
              "Concat host inputs must be INT64 shape vectors.");
    SameType(first, x);
    Require(x.shape.size() == shape.size(), "Concat input rank mismatch.");
    for (size_t d = 0; d < shape.size(); ++d)
      Require(d == axis || x.shape[d] == shape[d], "Concat non-axis dimensions must match.");
    Require(x.shape[axis] <= std::numeric_limits<int64_t>::max() - shape[axis],
            "Concat dimension is too large.");
    shape[axis] += x.shape[axis];
    inputs.push_back(&x);
  }
  const auto bytes = rt::ElementSize(first.data_type);
  Tensor y = device
                 ? Output(ctx, 0, first.data_type, shape)
                 : rt::MakeOutputTensor(first.data_type, shape,
                                        rt::PackedByteSize(first.data_type, Count(shape)), nullptr);
  if (y.element_count()) {
    const auto rows = shape.product(0, axis, "Concat rows");
    const auto cell = shape.product(axis + 1, shape.size(), "Concat inner") * bytes;
    size_t offset = 0;
    for (const Tensor *x : inputs) {
      const auto width = x->shape[axis] * cell;
      if (!width)
        continue;
      if (device)
        ml_cuda_compute::CopyRows(x->device_data(), static_cast<char *>(y.device_data()) + offset,
                                  width, shape[axis] * cell, rows);
      else
        std::memcpy(y.mutable_bytes() + offset, x->bytes(), width);
      offset += width;
    }
  }
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
