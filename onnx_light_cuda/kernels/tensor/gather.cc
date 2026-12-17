// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/tensor/gather.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunGather(rt::RuntimeContext &ctx) {
  UnaryArity(2);
  const Tensor &x = rt::GetInput(*node_, 0, ctx), &indices = rt::GetInput(*node_, 1, ctx);
  Require(indices.data_type == DataType::INT64, "Gather indices must be INT64.");
  Require(x.data_type != DataType::STRING, "Gather does not support STRING.");
  int64_t axis = Axis(rt::GetAttributeIntOrDefault(*node_, "axis", 0), x.shape.size());
  Shape shape;
  shape.assign(x.shape.begin(), x.shape.begin() + axis);
  for (int64_t dim : indices.shape)
    shape.push_back(dim);
  for (size_t d = axis + 1; d < x.shape.size(); ++d)
    shape.push_back(x.shape[d]);
  if (!x.is_device_resident()) {
    Require(x.data_type == DataType::INT64 && x.shape.size() == 1 &&
                x.size_bytes() == rt::PackedByteSize(DataType::INT64, Count(x.shape)),
            "Gather host input must be an INT64 shape vector.");
    const auto bytes = rt::PackedByteSize(DataType::INT64, Count(shape));
    std::vector<int64_t> offsets(indices.element_count());
    ReadControl(indices, ctx, offsets.data(), bytes);
    Tensor y = rt::MakeOutputTensor(DataType::INT64, shape, bytes, nullptr);
    for (size_t i = 0; i < offsets.size(); ++i) {
      auto index = offsets[i];
      if (index < 0)
        index += x.shape[0];
      Require(index >= 0 && index < x.shape[0], "Gather index out of bounds.");
      std::memcpy(y.mutable_bytes() + i * sizeof(index), x.bytes() + index * sizeof(index),
                  sizeof(index));
    }
    Put(ctx, 0, std::move(y));
    return;
  }
  Input(ctx, 0);
  Tensor uploaded;
  if (indices.is_device_resident()) {
    Input(ctx, 1);
  } else {
    uploaded = Temporary(ctx, DataType::INT64, indices.shape);
    Require(indices.size_bytes() == uploaded.size_bytes(), "invalid Gather indices buffer size.");
    ml_cuda_compute::Copy(sym::GPUIndex(ctx.device()), uploaded.device_data(), indices.bytes(),
                          indices.size_bytes(), ml_cuda_compute::CopyKind::kHostToDevice);
  }
  Tensor y = Output(ctx, 0, x.data_type, shape);
  Tensor error = Temporary(ctx, DataType::INT32, {});
  const auto *index_data =
      indices.is_device_resident() ? indices.device_data() : uploaded.device_data();
  ml_cuda_compute::Gather(x.device_data(), static_cast<const int64_t *>(index_data),
                          y.device_data(), rt::ElementSize(x.data_type),
                          x.shape.product(0, axis, "Gather"), x.shape[axis],
                          x.shape.product(axis + 1, x.shape.size(), "Gather"),
                          indices.element_count(), static_cast<int32_t *>(error.device_data()));
  int32_t invalid = 0;
  ml_cuda_compute::Copy(sym::GPUIndex(ctx.device()), &invalid, error.device_data(), sizeof(invalid),
                        ml_cuda_compute::CopyKind::kDeviceToHost);
  Require(invalid == 0, "Gather index out of bounds.");
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
