// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/math/matmul_nbits.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

#include <cstddef>

namespace onnx_light_cuda::transformer {

void TransformerKernel::RunMatMulNBits(rt::RuntimeContext &ctx) {
  Require(node_->input_size() >= 3 && node_->input_size() <= 6,
          "MatMulNBits requires A, B and scales.");
  for (int i = 3; i < node_->input_size(); ++i)
    Require(node_->input(i).empty(), "MatMulNBits does not support zero_points, g_idx or bias.");
  rt::RequireOutputCount(*node_, 1);

  const auto k = rt::GetAttributeIntOrDefault(*node_, "K", 0);
  const auto n = rt::GetAttributeIntOrDefault(*node_, "N", 0);
  const auto bits = rt::GetAttributeIntOrDefault(*node_, "bits", 4);
  constexpr int64_t block_size = 32;
  Require(k > 0 && n > 0, "MatMulNBits requires positive K and N.");
  Require(bits == 2 || bits == 4 || bits == 8, "MatMulNBits requires bits=2, 4 or 8.");
  Require(rt::GetAttributeIntOrDefault(*node_, "block_size", 0) == block_size,
          "MatMulNBits requires block_size=32.");
  Require(rt::GetAttributeIntOrDefault(*node_, "accuracy_level", 0) == 0 &&
              rt::GetAttributeIntOrDefault(*node_, "weight_prepacked", 0) == 0,
          "MatMulNBits requires default accuracy_level and weight_prepacked=0.");

  const Tensor &a = Input(ctx, 0), &b = Input(ctx, 1), &scales = Input(ctx, 2);
  const auto type = Type(a);
  Require(!a.shape.empty() && a.shape.back() == k, "MatMulNBits A must have last dimension K.");
  constexpr auto max_bytes = static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max());
  Require(std::max({a.size_bytes(), b.size_bytes(), scales.size_bytes()}) <= max_bytes,
          "MatMulNBits input byte size exceeds the addressable range.");
  const auto blocks = 1 + (k - 1) / block_size;
  Require(b.data_type == DataType::UINT8 && b.shape == Shape{n, blocks, block_size * bits / 8},
          "MatMulNBits B must be UINT8 with shape [N, ceil(K/32), 32*bits/8].");
  Require(a.data_type == scales.data_type && scales.shape == Shape{Count(Shape{n, blocks})},
          "MatMulNBits scales must have A's type and shape [N*ceil(K/32)].");

  Shape shape = a.shape;
  shape.back() = n;
  const auto count = Count(shape);
  Require(static_cast<uint64_t>(count) <= max_bytes / a.element_size(),
          "MatMulNBits output byte size exceeds the addressable range.");
  Tensor y = Output(ctx, 0, a.data_type, shape);
  if (count)
    ml_cuda_compute::MatMulNBits(a.device_data(), static_cast<const uint8_t *>(b.device_data()),
                                 scales.device_data(), y.device_data(), type,
                                 static_cast<int>(bits), count / n, n, k);
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
