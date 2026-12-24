// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/math/binary_elementwise.h"
#include "ml_cuda_compute/math/sigmoid.h"
#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda {
namespace transformer {
namespace {

namespace compute = ml_cuda_compute;
using compute::BinaryOp;
using compute::BinaryType;

enum TypeMask : unsigned {
  kFloat = 1,
  kSigned = 2,
  kUnsigned = 4,
  kBool = 8,
  kPowBase = 16,
  kPRelu = 32,
  kInteger = kSigned | kUnsigned,
  kNumeric = kFloat | kInteger
};

struct BinaryDtype {
  DataType onnx;
  BinaryType cuda;
  unsigned mask;
};

constexpr BinaryDtype kBinaryDtypes[] = {
    {DataType::FLOAT16, BinaryType::Float16, kFloat | kPowBase | kPRelu},
    {DataType::FLOAT, BinaryType::Float32, kFloat | kPowBase | kPRelu},
    {DataType::DOUBLE, BinaryType::Float64, kFloat | kPowBase | kPRelu},
    {DataType::BFLOAT16, BinaryType::BFloat16, kFloat | kPowBase | kPRelu},
    {DataType::INT8, BinaryType::Int8, kSigned},
    {DataType::INT16, BinaryType::Int16, kSigned},
    {DataType::INT32, BinaryType::Int32, kSigned | kPowBase | kPRelu},
    {DataType::INT64, BinaryType::Int64, kSigned | kPowBase | kPRelu},
    {DataType::UINT8, BinaryType::UInt8, kUnsigned},
    {DataType::UINT16, BinaryType::UInt16, kUnsigned},
    {DataType::UINT32, BinaryType::UInt32, kUnsigned | kPRelu},
    {DataType::UINT64, BinaryType::UInt64, kUnsigned | kPRelu},
    {DataType::BOOL, BinaryType::Bool, kBool},
};

struct BinarySpec {
  const char *name;
  BinaryOp op;
  unsigned types;
  int64_t since = 7; // Earlier opsets use legacy axis-based broadcasting.
};

constexpr BinarySpec kBinarySpecs[] = {
    {"Add", BinaryOp::Add, kNumeric},
    {"Sub", BinaryOp::Sub, kNumeric},
    {"Mul", BinaryOp::Mul, kNumeric},
    {"Div", BinaryOp::Div, kNumeric},
    {"Pow", BinaryOp::Pow, kPowBase},
    {"Mod", BinaryOp::Mod, kNumeric, 10},
    {"PRelu", BinaryOp::PRelu, kPRelu},
    {"Equal", BinaryOp::Equal, kNumeric | kBool},
    {"Less", BinaryOp::Less, kNumeric},
    {"LessOrEqual", BinaryOp::LessOrEqual, kNumeric, 12},
    {"Greater", BinaryOp::Greater, kNumeric},
    {"GreaterOrEqual", BinaryOp::GreaterOrEqual, kNumeric, 12},
    {"And", BinaryOp::And, kBool},
    {"Or", BinaryOp::Or, kBool},
    {"Xor", BinaryOp::Xor, kBool},
    {"BitwiseAnd", BinaryOp::BitwiseAnd, kInteger, 18},
    {"BitwiseOr", BinaryOp::BitwiseOr, kInteger, 18},
    {"BitwiseXor", BinaryOp::BitwiseXor, kInteger, 18},
    {"BitShift", BinaryOp::ShiftLeft, kInteger, 11},
    {"SwiGLU", BinaryOp::SwiGLU, kFloat, 28},
    {"GeGLU", BinaryOp::GeGLU, kFloat, 29},
};

const BinaryDtype &GetBinaryDtype(int32_t type, unsigned allowed, const char *op, int operand) {
  for (const auto &dtype : kBinaryDtypes)
    if (dtype.onnx == type && (dtype.mask & allowed))
      return dtype;
  throw std::invalid_argument("onnx_light_cuda: " + std::string(op) + " input " +
                              std::to_string(operand) + " has unsupported element type " +
                              std::to_string(type) + ".");
}

class BinaryElementwiseKernel final : public rt::KernelBase {
public:
  BinaryElementwiseKernel(const NodeProto &node, const rt::KernelContext &ctx, BinarySpec spec)
      : KernelBase(ctx), spec_(spec), kernel_name_("onnx_light_cuda::" + std::string(spec.name)) {
    set_node(node);
  }

  /// Allows reuse only for donor classes with the output's element width.
  /// The runtime's exact-byte-size check then rejects broadcast operands,
  /// and each thread reads its operands before writing its output element.
  /// Conservatively excludes comparisons and Pow's potentially mixed-type RHS.
  bool MayRunInPlace(int input_index, int output_index) const noexcept override {
    return output_index == 0 && !compute::IsComparison(spec_.op) &&
           (spec_.op != BinaryOp::Pow || input_index == 0);
  }

  void Run(rt::RuntimeContext &ctx) override {
    const NodeProto &node = *node_;
    const int64_t opset = ctx_.opset.version;
    Require(sym::IsGPU(ctx.device()), node.op_type() + " requires a CUDA device context.");
    if (opset < spec_.since)
      throw std::invalid_argument("onnx_light_cuda: " + node.op_type() + " requires ONNX opset " +
                                  std::to_string(spec_.since) + " or later (got " +
                                  std::to_string(opset) + ").");
    rt::RequireInputCount(node, 2);
    rt::RequireOutputCount(node, 1);
    const int device_index = sym::GPUIndex(ctx.device());
    compute::SetDevice(device_index);
    const Tensor &a = DeviceInput(node, ctx, 0), &b = DeviceInput(node, ctx, 1);
    const BinaryDtype &lhs = GetBinaryDtype(a.data_type, spec_.types, spec_.name, 0);
    BinaryOp op = spec_.op;
    BinaryType rhs_type = lhs.cuda;
    if (op == BinaryOp::Pow)
      rhs_type = GetBinaryDtype(b.data_type, kNumeric, spec_.name, 1).cuda;
    else
      SameType(a, b);

    float alpha = 1.f;
    if (op == BinaryOp::Mod) {
      const auto fmod = rt::GetAttributeIntOrDefault(node, "fmod", 0);
      Require(fmod == 0 || fmod == 1, "Mod fmod must be 0 or 1.");
      Require(fmod == 1 || !(lhs.mask & kFloat) || opset >= 28,
              "Floating-point Mod requires fmod=1 before opset 28.");
      if (fmod)
        op = BinaryOp::Fmod;
    } else if (op == BinaryOp::ShiftLeft) {
      const std::string direction = rt::GetRequiredAttributeString(node, "direction");
      Require(direction == "LEFT" || direction == "RIGHT",
              "BitShift direction must be LEFT or RIGHT.");
      Require(!(lhs.mask & kSigned) || opset >= 28, "Signed BitShift requires opset 28 or later.");
      if (direction == "RIGHT")
        op = BinaryOp::ShiftRight;
    } else if (op == BinaryOp::SwiGLU) {
      alpha = rt::GetAttributeFloatOrDefault(node, "alpha", 1.f);
    } else if (op == BinaryOp::GeGLU) {
      const auto approximate = rt::GetAttributeStringOrDefault(node, "approximate", "none");
      Require(approximate == "none" || approximate == "tanh",
              "GeGLU approximate must be none or tanh.");
      if (approximate == "tanh")
        op = BinaryOp::GeGLUTanh;
    }

    const bool gated = spec_.op == BinaryOp::SwiGLU || spec_.op == BinaryOp::GeGLU;
    if (gated && node.domain() != "onnx_light_cuda")
      Require(a.shape == b.shape, node.op_type() + " requires identical input shapes.");
    const Shape shape = Broadcast(a.shape, b.shape);
    if (op == BinaryOp::PRelu)
      Require(a.shape == shape, "PRelu slope must broadcast to the input shape.");
    const int32_t output_type = compute::IsComparison(op) ? DataType::BOOL : a.data_type;
    Tensor y = Output(ctx, 0, output_type, shape);
    ctx.RecordKernelUsage(kernel_name_);
    if (y.element_count()) {
      const auto a_layout = Layout(a.shape, shape), b_layout = Layout(b.shape, shape);
      if (compute::BinaryNeedsErrorBuffer(op, lhs.cuda)) {
        const DeviceErrorFlag flag(ctx, DeviceError::kIntegerArithmetic);
        compute::BinaryElementwise(op, lhs.cuda, rhs_type, a.device_data(), b.device_data(),
                                   y.device_data(), y.element_count(), a_layout, b_layout,
                                   flag.data(), alpha);
        flag.Check(node.op_type() +
                   " encountered a zero divisor or an out-of-range integer result.");
      } else {
        compute::BinaryElementwise(op, lhs.cuda, rhs_type, a.device_data(), b.device_data(),
                                   y.device_data(), y.element_count(), a_layout, b_layout, nullptr,
                                   alpha);
      }
    }
    rt::SetOutput(node, 0, std::move(y), ctx);
  }

private:
  BinarySpec spec_;
  std::string kernel_name_;
};

} // namespace

void TransformerKernel::RunSigmoid(rt::RuntimeContext &ctx) {
  UnaryArity(1);
  const Tensor &x = Input(ctx, 0);
  const auto type = Type(x);
  Tensor y = Output(ctx, 0, x.data_type, x.shape);
  compute::Sigmoid(x.device_data(), y.device_data(), type, y.element_count());
  Put(ctx, 0, std::move(y));
}

} // namespace transformer

void RegisterBinaryElementwiseKernels(sym::Device device) {
  using namespace transformer;
  const auto register_spec = [device](const BinarySpec &spec, const char *domain) {
    KernelRegistration info;
    info.domain = domain;
    info.op_type = spec.name;
    info.device = device;
    info.kernel_name = "onnx_light_cuda::" + info.op_type;
    info.since_version = spec.since;
    for (const BinaryDtype &type : kBinaryDtypes) {
      if (type.mask & spec.types)
        info.types.push_back(type.onnx);
    }
    RegisterKernel(std::move(info), [spec](const NodeProto &node, rt::RuntimeContext &,
                                           const rt::KernelContext &ctx) {
      return std::make_unique<BinaryElementwiseKernel>(node, ctx, spec);
    });
  };
  for (const BinarySpec &spec : kBinarySpecs)
    register_spec(spec, "");
  register_spec({"SwiGLU", BinaryOp::SwiGLU, kFloat, 1}, "onnx_light_cuda");
}

} // namespace onnx_light_cuda
