// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "onnx_light_cuda/kernels/transformer/transformer_kernels.h"

#include "ml_cuda_compute/runtime.h"
#include "ml_cuda_compute/types.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_light_cuda/kernels/kernel_registration.h"
#include "onnx_light_cuda/memory/cuda_arena.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace onnx_light_cuda {
namespace rt = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym = ONNX_LIGHT_NAMESPACE::core::symbolic;
using ONNX_LIGHT_NAMESPACE::NodeProto;
using rt::DataType;
using rt::Shape;
using rt::Tensor;
namespace transformer {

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

inline int64_t Count(const Shape &shape) { return shape.product(0, shape.size(), "CUDA kernel"); }

inline Shape Broadcast(const Shape &a, const Shape &b) {
  Shape out;
  out.assign(std::max(a.size(), b.size()), 1);
  for (size_t i = 0; i < out.size(); ++i) {
    int64_t da = i + a.size() < out.size() ? 1 : a[i + a.size() - out.size()];
    int64_t db = i + b.size() < out.size() ? 1 : b[i + b.size() - out.size()];
    Require(da >= 0 && db >= 0 && (da == db || da == 1 || db == 1),
            "incompatible broadcast dimensions.");
    out[i] = da == 1 ? db : da;
  }
  Count(out);
  return out;
}

inline ml_cuda_compute::BroadcastLayout Layout(const Shape &input, const Shape &output) {
  Require(input.size() <= output.size(), "invalid broadcast rank.");
  ml_cuda_compute::BroadcastLayout result;
  result.rank = static_cast<int>(output.size());
  int64_t stride = 1;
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

/// Checks that a tensor's buffer is CUDA memory on its device, unless a native
/// CudaArena allocated it, which guarantees it without a CUDA runtime query.
inline void RequireCudaMemory(const Tensor &tensor) {
  if (tensor.size_bytes() != 0 && !NativeCudaArena(tensor))
    ml_cuda_compute::RequireDevicePointer(sym::GPUIndex(tensor.device()), tensor.device_data());
}

inline void ReadControl(const Tensor &x, rt::RuntimeContext &ctx, void *target, size_t bytes) {
  Require(x.size_bytes() == bytes, "invalid control tensor buffer size.");
  if (!bytes)
    return;
  if (x.is_device_resident()) {
    Require(x.device() == ctx.device(), "control tensor must reside on the context's GPU.");
    ml_cuda_compute::Copy(sym::GPUIndex(ctx.device()), target, x.device_data(), bytes,
                          ml_cuda_compute::CopyKind::kDeviceToHost);
  } else {
    std::memcpy(target, x.bytes(), bytes);
  }
}

inline std::vector<int64_t> Indices(const Tensor &x, rt::RuntimeContext &ctx, size_t max_count,
                                    const char *description, bool allow_int32 = false) {
  Require(x.shape.size() == 1 && Count(x.shape) <= static_cast<int64_t>(max_count) &&
              (x.data_type == DataType::INT64 || (allow_int32 && x.data_type == DataType::INT32)),
          description);
  std::vector<int64_t> values(x.element_count());
  if (x.data_type == DataType::INT64) {
    ReadControl(x, ctx, values.data(), values.size() * sizeof(int64_t));
  } else {
    std::vector<int32_t> input(values.size());
    ReadControl(x, ctx, input.data(), input.size() * sizeof(int32_t));
    std::copy(input.begin(), input.end(), values.begin());
  }
  return values;
}

inline const Tensor &DeviceInput(const NodeProto &node, const rt::RuntimeContext &ctx, int index) {
  const Tensor &x = rt::GetInput(node, index, ctx);
  if (!x.is_device_resident() || x.device() != ctx.device())
    throw std::invalid_argument("onnx_light_cuda: " + node.op_type() + " input " +
                                std::to_string(index) + " must reside on the context's GPU.");
  if (x.size_bytes() != rt::PackedByteSize(x.data_type, Count(x.shape)))
    throw std::invalid_argument("onnx_light_cuda: " + node.op_type() +
                                " input buffer does not match its shape and data type.");
  RequireCudaMemory(x);
  return x;
}

inline Tensor Output(rt::RuntimeContext &ctx, int slot, int32_t type, const Shape &shape) {
  Tensor tensor = ctx.MakeOutputTensor(slot, type, shape, rt::PackedByteSize(type, Count(shape)));
  RequireCudaMemory(tensor);
  return tensor;
}

inline Tensor Temporary(rt::RuntimeContext &ctx, int32_t type, const Shape &shape) {
  Tensor tensor = ctx.MakeTemporaryTensor(type, shape, rt::PackedByteSize(type, Count(shape)));
  RequireCudaMemory(tensor);
  return tensor;
}

/// Device flag a kernel sets when it detects invalid data. With the native
/// arena, the arena's flag is checked later, at the next synchronization or
/// host copy, so the kernel does not block the host. Otherwise a temporary
/// flag is read back by :cpp:func:`Check`, which waits for the kernel.
class DeviceErrorFlag {
public:
  DeviceErrorFlag(rt::RuntimeContext &ctx, DeviceError kind) : ctx_(ctx) {
    if (CudaArena *arena = NativeCudaArena(ctx)) {
      data_ = arena->ErrorFlag(kind);
    } else {
      flag_ = Temporary(ctx, DataType::INT32, {});
      data_ = static_cast<int32_t *>(flag_.device_data());
      ml_cuda_compute::ZeroAsync(sym::GPUIndex(ctx.device()), data_, sizeof(int32_t));
    }
  }

  int32_t *data() const noexcept { return data_; }

  /// Throws ``message`` if the temporary flag is set; deferred with the native arena.
  void Check(const std::string &message) const {
    if (!flag_.is_device_resident())
      return;
    int32_t invalid = 0;
    ml_cuda_compute::Copy(sym::GPUIndex(ctx_.device()), &invalid, data_, sizeof(invalid),
                          ml_cuda_compute::CopyKind::kDeviceToHost);
    Require(invalid == 0, message);
  }

private:
  rt::RuntimeContext &ctx_;
  Tensor flag_;
  int32_t *data_ = nullptr;
};

/// Waits for queued kernels before a temporary workspace returns to the arena,
/// unless the native arena frees or reuses it in legacy-default-stream order.
inline void WaitBeforeReleasingWorkspace(rt::RuntimeContext &ctx) {
  if (!UsesNativeCudaArena(ctx))
    ml_cuda_compute::Synchronize(sym::GPUIndex(ctx.device()));
}

inline ml_cuda_compute::ScalarType Type(const Tensor &x) {
  switch (x.data_type) {
  case DataType::FLOAT16:
    return ml_cuda_compute::ScalarType::Float16;
  case DataType::FLOAT:
    return ml_cuda_compute::ScalarType::Float32;
  case DataType::BFLOAT16:
    return ml_cuda_compute::ScalarType::BFloat16;
  default:
    throw std::invalid_argument("CUDA kernel requires FLOAT16, FLOAT or BFLOAT16.");
  }
}

inline void SameType(const Tensor &x, const Tensor &other) {
  Require(x.data_type == other.data_type, "input data types must match.");
}

class TransformerKernel final : public rt::KernelBase {
public:
  TransformerKernel(const NodeProto &node, const rt::KernelContext &ctx)
      : KernelBase(ctx), kernel_name_("onnx_light_cuda::" + node.op_type()) {
    set_node(node);
  }

  void Run(rt::RuntimeContext &ctx) override {
    const std::string &op = node_->op_type();
    if (!sym::IsGPU(ctx.device()))
      throw std::invalid_argument("onnx_light_cuda: " + op + " requires a CUDA device context.");
    ctx.RecordKernelUsage(kernel_name_);
    ml_cuda_compute::SetDevice(sym::GPUIndex(ctx.device()));
    if (op == "Concat")
      RunConcat(ctx);
    else if (op == "Gather")
      RunGather(ctx);
    else if (op == "Cast")
      RunCast(ctx);
    else if (op == "Expand")
      RunExpand(ctx);
    else if (op == "Transpose")
      RunTranspose(ctx);
    else if (op == "MatMul" || op == "MatMulTransposedB")
      RunMatMul(ctx);
    else if (op == "MatMulNBits")
      RunMatMulNBits(ctx);
    else if (op == "Sigmoid")
      RunSigmoid(ctx);
    else if (op == "RMSNormalization" || op == "SkipSimplifiedLayerNormalization")
      RunRMS(ctx);
    else if (op == "RotaryEmbedding")
      RunRotary(ctx);
    else if (op == "HalfRotaryEmbedding")
      RunHalfRotary(ctx);
    else if (op == "Attention")
      RunAttention(ctx);
    else if (op == "Softmax" || op == "ReduceMean")
      RunReduction(ctx);
    else if (op == "Sqrt" || op == "Cos" || op == "Sin" || op == "Neg")
      RunUnary(ctx);
    else if (op == "Range")
      RunRange(ctx);
    else if (op == "Where")
      RunWhere(ctx);
    else if (op == "Tile")
      RunTile(ctx);
    else if (op == "Slice")
      RunSlice(ctx);
    else
      throw std::logic_error("Unknown CUDA transformer kernel: " + op);
  }

private:
  const std::string kernel_name_;

  const Tensor &Input(rt::RuntimeContext &ctx, int index) const {
    return DeviceInput(*node_, ctx, index);
  }

  const Tensor *Optional(rt::RuntimeContext &ctx, int index) const {
    return rt::GetOptionalInput(*node_, index, ctx) ? &Input(ctx, index) : nullptr;
  }

  bool HasOutput(int slot) const {
    return slot < node_->output_size() && !node_->output(slot).empty();
  }

  void Put(rt::RuntimeContext &ctx, int slot, Tensor value) const {
    rt::SetOutput(*node_, slot, std::move(value), ctx);
  }

  void UnaryArity(int inputs) const {
    rt::RequireInputCount(*node_, inputs);
    rt::RequireOutputCount(*node_, 1);
  }

  void RunConcat(rt::RuntimeContext &ctx);
  void RunGather(rt::RuntimeContext &ctx);
  void RunCast(rt::RuntimeContext &ctx);
  void RunExpand(rt::RuntimeContext &ctx);
  void RunTranspose(rt::RuntimeContext &ctx);
  void RunMatMul(rt::RuntimeContext &ctx);
  void RunMatMulNBits(rt::RuntimeContext &ctx);
  void RunSigmoid(rt::RuntimeContext &ctx);
  void RunRMS(rt::RuntimeContext &ctx);
  void RunRotary(rt::RuntimeContext &ctx);
  void RunHalfRotary(rt::RuntimeContext &ctx);
  void RunAttention(rt::RuntimeContext &ctx);
  void RunReduction(rt::RuntimeContext &ctx);
  void RunUnary(rt::RuntimeContext &ctx);
  void RunRange(rt::RuntimeContext &ctx);
  void RunWhere(rt::RuntimeContext &ctx);
  void RunTile(rt::RuntimeContext &ctx);
  void RunSlice(rt::RuntimeContext &ctx);
};

} // namespace transformer
} // namespace onnx_light_cuda
