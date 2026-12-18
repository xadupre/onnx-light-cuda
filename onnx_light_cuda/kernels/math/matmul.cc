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
    struct Call {
      const void *a, *b;
      void *y;
      int m, batches;
    };
    std::vector<Call> calls;
    const auto batches = Count(batch);
    if ((!br || !k) && batches <= max_int / m) {
      calls.push_back(
          {a.device_data(), b.device_data(), y.device_data(), static_cast<int>(m * batches), 1});
    } else if (batch == a_batch && batch == b_batch && batches <= max_int) {
      calls.push_back({a.device_data(), b.device_data(), y.device_data(), static_cast<int>(m),
                       static_cast<int>(batches)});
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
      const auto *ap = static_cast<const char *>(a.device_data());
      const auto *bp = static_cast<const char *>(b.device_data());
      auto *yp = static_cast<char *>(y.device_data());
      calls.reserve(batches);
      for (int64_t i = 0; i < batches; ++i)
        calls.push_back({k ? ap + offset(i, la) * m * k * bytes : ap,
                         k ? bp + offset(i, lb) * k * n * bytes : bp, yp + i * m * n * bytes,
                         static_cast<int>(m), 1});
    }
    const int ni = static_cast<int>(n), ki = static_cast<int>(k);
    size_t workspace_bytes = 0;
    for (const Call &call : calls)
      workspace_bytes =
          std::max(workspace_bytes,
                   ml_cuda_compute::MatMulWorkspaceSize(call.a, call.b, call.y, type, call.m, ni,
                                                        ki, transpose_b, call.batches));
    // cuBLASLt allocates nothing: its workspace comes from the context's arena.
    Tensor workspace;
    if (workspace_bytes)
      workspace = Temporary(ctx, DataType::UINT8, Shape{static_cast<int64_t>(workspace_bytes)});
    for (const Call &call : calls)
      ml_cuda_compute::MatMul(call.a, call.b, call.y, type, call.m, ni, ki, transpose_b,
                              call.batches, workspace_bytes ? workspace.device_data() : nullptr,
                              workspace_bytes);
    if (workspace_bytes)
      WaitBeforeReleasingWorkspace(ctx);
  }
  Put(ctx, 0, std::move(y));
}

} // namespace onnx_light_cuda::transformer
