// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/math/matmul.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda::transformer {
void TransformerKernel::RunMatMul(rt::RuntimeContext &ctx) {
  rt::RequireInputCount(*node_, 2);
  rt::RequireOutputCount(*node_, 1);
  const Tensor &a = Input(ctx, 0), &b = Input(ctx, 1);
  auto type = Type(a);
  SameType(a, b);
  const bool transpose_b = node_->op_type() == "MatMulTransposedB";
  Require(a.shape.size() >= 2 && b.shape.size() >= 2 && (!transpose_b || b.shape.size() == 2),
          "MatMul requires rank >= 2, and MatMulTransposedB requires a rank-2 right operand.");
  const size_t ar = a.shape.size() - 2, br = b.shape.size() - 2;
  const int64_t m = a.shape[ar], k = a.shape.back(), n = transpose_b ? b.shape[br] : b.shape.back();
  Require(k == (transpose_b ? b.shape.back() : b.shape[br]),
          "MatMul contraction dimension mismatch.");
  constexpr auto max_int = std::numeric_limits<int>::max();
  Require(std::max({m, n, k}) <= max_int, "MatMul dimension too large.");
  Shape a_batch, b_batch;
  a_batch.assign(a.shape.begin(), a.shape.begin() + ar);
  b_batch.assign(b.shape.begin(), b.shape.begin() + br);
  const Shape batch = Broadcast(a_batch, b_batch);
  Shape shape = batch;
  shape.push_back(m);
  shape.push_back(n);
  Tensor y = Output(ctx, 0, a.data_type, shape);
  if (y.element_count()) {
    const auto batches = Count(batch);
    if ((!br || !k) && batches <= max_int / m) {
      ml_cuda_compute::MatMul(a.device_data(), b.device_data(), y.device_data(), type,
                              static_cast<int>(m * batches), static_cast<int>(n),
                              static_cast<int>(k), transpose_b);
    } else if (batch == a_batch && batch == b_batch && batches <= max_int) {
      ml_cuda_compute::MatMul(a.device_data(), b.device_data(), y.device_data(), type,
                              static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
                              transpose_b, static_cast<int>(batches));
    } else {
      const auto bytes = rt::ElementSize(a.data_type);
      auto la = Layout(a_batch, batch), lb = Layout(b_batch, batch);
      const auto offset = [](int64_t index, const ml_cuda_compute::BroadcastLayout &layout) {
        int64_t result = 0;
        for (int d = layout.rank - 1; d >= 0; --d) {
          result += (index % layout.dims[d]) * layout.strides[d];
          index /= layout.dims[d];
        }
        return result;
      };
      for (int64_t i = 0; i < batches; ++i) {
        const auto *ap = static_cast<const char *>(a.device_data());
        const auto *bp = static_cast<const char *>(b.device_data());
        auto *yp = static_cast<char *>(y.device_data()) + i * m * n * bytes;
        ml_cuda_compute::MatMul(k ? ap + offset(i, la) * m * k * bytes : ap,
                                k ? bp + offset(i, lb) * k * n * bytes : bp, yp, type,
                                static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
                                transpose_b);
      }
    }
  }
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
