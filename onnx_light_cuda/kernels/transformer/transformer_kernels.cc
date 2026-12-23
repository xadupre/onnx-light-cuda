// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda {
using namespace transformer;
void RegisterTransformerKernels(sym::Device device) {
  RegisterBinaryElementwiseKernels(device);
  for (const char *name : {"Attention",
                           "Cast",
                           "Concat",
                           "Cos",
                           "Expand",
                           "Gather",
                           "HalfRotaryEmbedding",
                           "MatMul",
                           "MatMulNBits",
                           "Neg",
                           "Range",
                           "ReduceMean",
                           "RMSNormalization",
                           "RotaryEmbedding",
                           "Sigmoid",
                           "Sin",
                           "SkipSimplifiedLayerNormalization",
                           "Slice",
                           "Softmax",
                           "Sqrt",
                           "Tile",
                           "Transpose",
                           "Where"}) {
    KernelRegistration info;
    info.domain = std::string(name) == "SkipSimplifiedLayerNormalization" ? "com.microsoft" : "";
    info.op_type = name;
    if (info.op_type == "HalfRotaryEmbedding")
      info.domain = "intermediate";
    info.device = device;
    info.kernel_name = "onnx_light_cuda::" + std::string(name);
    info.types = {DataType::FLOAT, DataType::FLOAT16, DataType::BFLOAT16};
    if (info.op_type == "MatMulNBits") {
      info.domain = "com.microsoft";
      info.since_version = 1;
    }
    if (info.op_type == "Cast")
      info.types.push_back(DataType::INT64);
    if (info.op_type == "Range") {
      info.types = {DataType::INT64};
      info.since_version = 11;
    }
    if (info.op_type == "Expand" || info.op_type == "Concat" || info.op_type == "Slice" ||
        info.op_type == "Tile" || info.op_type == "Where") {
      info.types.push_back(DataType::BOOL);
      if (info.op_type != "Expand")
        info.types.push_back(DataType::INT64);
    }
    RegisterKernel(std::move(info),
                   [](const NodeProto &node, rt::RuntimeContext &, const rt::KernelContext &ctx) {
                     return std::make_unique<TransformerKernel>(node, ctx);
                   });
  }
  // Fused replacements of decomposed subgraphs, see optimize_model_for_cuda.
  for (const char *name : {"Attention", "RMSNormalization", "SkipSimplifiedLayerNormalization"}) {
    KernelRegistration info;
    info.domain = "onnx_light_cuda";
    info.op_type = name;
    info.since_version = 1;
    info.device = device;
    info.kernel_name = "onnx_light_cuda::" + std::string(name);
    info.types = {DataType::FLOAT, DataType::FLOAT16, DataType::BFLOAT16};
    RegisterKernel(std::move(info),
                   [](const NodeProto &node, rt::RuntimeContext &, const rt::KernelContext &ctx) {
                     return std::make_unique<TransformerKernel>(node, ctx);
                   });
  }
  KernelRegistration transposed_matmul;
  transposed_matmul.domain = "onnx_light_cuda";
  transposed_matmul.op_type = "MatMulTransposedB";
  transposed_matmul.device = device;
  transposed_matmul.kernel_name = "onnx_light_cuda::MatMulTransposedB";
  transposed_matmul.types = {DataType::FLOAT, DataType::FLOAT16, DataType::BFLOAT16};
  RegisterKernel(std::move(transposed_matmul),
                 [](const NodeProto &node, rt::RuntimeContext &, const rt::KernelContext &ctx) {
                   return std::make_unique<TransformerKernel>(node, ctx);
                 });
}

} // namespace onnx_light_cuda
