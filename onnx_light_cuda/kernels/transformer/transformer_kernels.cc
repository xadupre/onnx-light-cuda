// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cuda/kernels/transformer/transformer_kernel.h"

namespace onnx_light_cuda {
using namespace transformer;
void RegisterTransformerKernels(sym::Device device) {
  RegisterBinaryElementwiseKernels(device);
  for (const char *name :
       {"Attention", "Cast", "Concat", "Expand", "Gather", "MatMul", "RMSNormalization",
        "RotaryEmbedding", "Sigmoid", "SkipSimplifiedLayerNormalization", "Transpose"}) {
    KernelRegistration info;
    info.domain = std::string(name) == "SkipSimplifiedLayerNormalization" ? "com.microsoft" : "";
    info.op_type = name;
    info.device = device;
    info.kernel_name = "onnx_light_cuda::" + std::string(name);
    info.types = {DataType::FLOAT, DataType::FLOAT16, DataType::BFLOAT16};
    if (info.op_type == "Cast")
      info.types.push_back(DataType::INT64);
    if (info.op_type == "Concat")
      info.types = {DataType::INT64};
    if (info.op_type == "Expand")
      info.types = {DataType::FLOAT, DataType::FLOAT16, DataType::BFLOAT16, DataType::BOOL};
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
