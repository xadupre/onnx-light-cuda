// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunShapeConcat(rt::RuntimeContext &ctx) {
  rt::RequireMinInputCount(*node_, 1);
  rt::RequireOutputCount(*node_, 1);
  int64_t axis = rt::GetAttributeIntOrDefault(*node_, "axis", 0);
  Require(axis == 0 || axis == -1, "shape Concat only supports axis 0.");
  std::vector<int64_t> values;
  for (int i = 0; i < node_->input_size(); ++i) {
    const Tensor &input = rt::GetInput(*node_, i, ctx);
    Require(!input.is_device_resident() && input.data_type == DataType::INT64 &&
                input.shape.size() == 1 &&
                input.size_bytes() == rt::PackedByteSize(DataType::INT64, Count(input.shape)),
            "Concat only supports host INT64 shape vectors; no CPU data fallback.");
    size_t offset = values.size();
    values.resize(offset + input.element_count());
    if (input.size_bytes())
      std::memcpy(values.data() + offset, input.bytes(), input.size_bytes());
  }
  Tensor y = rt::MakeOutputTensor(DataType::INT64, {static_cast<int64_t>(values.size())},
                                  values.size() * sizeof(int64_t), nullptr);
  if (!values.empty())
    std::memcpy(y.mutable_bytes(), values.data(), y.size_bytes());
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
