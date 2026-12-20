# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the onnx-light-cuda registration API (no GPU required)."""

import unittest

from onnx_light.ext_test_case import ExtTestCase
from onnx_light.onnx_py._onnxpykernels import runtime

from onnx_light_cuda import (
    RegisteredKernel,
    register_kernel_for_session,
    register_kernel_global,
    register_kernels_for_session,
    registered_kernel_names,
    registered_kernels,
)


class TestRegister(ExtTestCase):
    def test_registered_kernels(self):
        self.assertEqual(
            tuple(k for k in registered_kernels() if k.op_type == "Abs"),
            (
                RegisteredKernel(
                    domain="ai.onnx",
                    op_type="Abs",
                    device="GPU0",
                    kernel_name="onnx_light_cuda::Abs",
                    types=(
                        "FLOAT",
                        "DOUBLE",
                        "INT32",
                        "INT64",
                        "FLOAT16",
                        "BFLOAT16",
                        "INT8",
                        "INT16",
                    ),
                    since_version=None,
                    until_version=None,
                ),
            ),
        )

    def test_registered_kernel_names(self):
        names = registered_kernel_names()
        self.assertEqual(names["Abs"], "onnx_light_cuda::Abs")
        self.assertEqual(
            set(names),
            {
                "Abs",
                "Add",
                "And",
                "Attention",
                "BitShift",
                "BitwiseAnd",
                "BitwiseOr",
                "BitwiseXor",
                "Cast",
                "Concat",
                "Cos",
                "Div",
                "Equal",
                "Expand",
                "Gather",
                "GeGLU",
                "Greater",
                "GreaterOrEqual",
                "HalfRotaryEmbedding",
                "Less",
                "LessOrEqual",
                "MatMul",
                "MatMulNBits",
                "MatMulTransposedB",
                "Mod",
                "Mul",
                "Neg",
                "Or",
                "PRelu",
                "Pow",
                "RMSNormalization",
                "Range",
                "ReduceMean",
                "RotaryEmbedding",
                "Sigmoid",
                "Sin",
                "SkipSimplifiedLayerNormalization",
                "Slice",
                "Softmax",
                "Sqrt",
                "Sub",
                "SwiGLU",
                "Tile",
                "Transpose",
                "Where",
                "Xor",
            },
        )

    def test_unknown_operator(self):
        with self.assertRaises(ValueError):
            register_kernel_global("", "Exp")

    def test_host_context_is_rejected(self):
        context = runtime.RuntimeContext(runtime.KernelContext(runtime.default_opset(18)))
        with self.assertRaises(ValueError):
            register_kernels_for_session(context)
        with self.assertRaises(ValueError):
            register_kernel_for_session(context, "", "Abs")


if __name__ == "__main__":
    unittest.main(verbosity=2)
