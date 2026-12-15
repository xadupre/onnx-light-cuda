# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for CUDA-specific model graph rewrites."""

import unittest

import numpy as np
from onnx_light.onnx_lib import helper, numpy_helper

import onnx_light_cuda as olc


class TestModelOptimization(unittest.TestCase):
    def test_swiglu_fuses_only_unshared_intermediates(self):
        for shared in (None, "sigmoid", "silu"):
            with self.subTest(shared=shared):
                graph = helper.make_graph(
                    [
                        helper.make_node("Sigmoid", ["gate"], ["sigmoid"]),
                        helper.make_node("Mul", ["sigmoid", "gate"], ["silu"]),
                        helper.make_node("Mul", ["up", "silu"], ["y"]),
                    ],
                    "swiglu",
                    [
                        helper.make_tensor_value_info("gate", 10, [2, 1, 7]),
                        helper.make_tensor_value_info("up", 10, [1, 3, 7]),
                    ],
                    [helper.make_tensor_value_info("y", 10, [2, 3, 7])],
                )
                if shared:
                    graph.output.append(helper.make_tensor_value_info(shared, 10, [2, 1, 7]))
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 24)])

                optimized = olc.optimize_model_for_cuda(model)

                self.assertEqual(len(model.graph.node), 3)
                if shared:
                    self.assertEqual(
                        [node.op_type for node in optimized.graph.node], ["Sigmoid", "Mul", "Mul"]
                    )
                else:
                    (node,) = optimized.graph.node
                    self.assertEqual((node.domain, node.op_type), ("onnx_light_cuda", "SwiGLU"))
                    self.assertEqual(list(node.input), ["gate", "up"])
                    self.assertEqual(list(node.output), ["y"])
                    self.assertEqual(optimized.opset_import[-1].domain, "onnx_light_cuda")

    def test_last_token_logits_preserves_original_shape_and_rejects_shared_logits(self):
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["x", "weights"], ["logits"])],
            "last_token_logits",
            [helper.make_tensor_value_info("x", 1, [1, "sequence", 7])],
            [helper.make_tensor_value_info("logits", 1, [1, "sequence", 5])],
            initializer=[numpy_helper.from_array(np.ones((7, 5), dtype=np.float32), "weights")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 24)])

        optimized = olc.optimize_model_for_cuda(model, last_token_logits=True)

        self.assertEqual(
            model.graph.output[0].type.tensor_type.shape.dim[1].dim_param, "sequence"
        )
        dim = optimized.graph.output[0].type.tensor_type.shape.dim[1]
        self.assertEqual(dim.dim_value, 1)
        self.assertFalse(dim.HasField("dim_param"))

        model.graph.node.append(helper.make_node("Identity", ["logits"], ["copy"]))
        model.graph.output.append(helper.make_tensor_value_info("copy", 1, [1, "sequence", 5]))
        with self.assertRaisesRegex(ValueError, "unshared rank-3 MatMul"):
            olc.optimize_model_for_cuda(model, last_token_logits=True)

    def test_prunes_unused_rms_outputs_without_shifting_used_outputs(self):
        graph = helper.make_graph(
            [
                helper.make_node(
                    "SkipSimplifiedLayerNormalization",
                    ["x", "skip", "scale"],
                    ["y", "mean", "inv", "residual"],
                    domain="com.microsoft",
                ),
                helper.make_node("Identity", ["residual"], ["z"]),
            ],
            "rms_outputs",
            [
                helper.make_tensor_value_info("x", 1, [1, 7]),
                helper.make_tensor_value_info("skip", 1, [1, 7]),
                helper.make_tensor_value_info("scale", 1, [7]),
            ],
            [helper.make_tensor_value_info(name, 1, [1, 7]) for name in ("y", "z")],
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 24), helper.make_opsetid("com.microsoft", 1)],
        )

        optimized = olc.optimize_model_for_cuda(model)

        self.assertEqual(list(model.graph.node[0].output), ["y", "mean", "inv", "residual"])
        self.assertEqual(list(optimized.graph.node[0].output), ["y", "", "", "residual"])
        model.graph.output.append(helper.make_tensor_value_info("inv", 1, [1, 1]))
        optimized = olc.optimize_model_for_cuda(model)
        self.assertEqual(list(optimized.graph.node[0].output), ["y", "", "inv", "residual"])

    def test_fuses_exclusive_static_transposed_matmul_weight(self):
        weight = np.arange(35, dtype=np.float32).reshape(5, 7)
        graph = helper.make_graph(
            [
                helper.make_node("Transpose", ["weight"], ["weight_t"], perm=[1, 0]),
                helper.make_node("MatMul", ["x", "weight_t"], ["y"]),
            ],
            "matmul_transposed_weight",
            [helper.make_tensor_value_info("x", 1, [1, 3, 7])],
            [helper.make_tensor_value_info("y", 1, [1, 3, 5])],
            initializer=[numpy_helper.from_array(weight, "weight")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])

        optimized = olc.optimize_model_for_cuda(model)

        self.assertEqual([node.op_type for node in model.graph.node], ["Transpose", "MatMul"])
        self.assertEqual(len(optimized.graph.node), 1)
        self.assertEqual(optimized.graph.node[0].domain, "onnx_light_cuda")
        self.assertEqual(optimized.graph.node[0].op_type, "MatMulTransposedB")
        self.assertEqual(optimized.graph.node[0].input[1], "weight")

    def test_keeps_transpose_used_by_multiple_nodes(self):
        graph = helper.make_graph(
            [
                helper.make_node("Transpose", ["weight"], ["weight_t"], perm=[1, 0]),
                helper.make_node("MatMul", ["x", "weight_t"], ["y"]),
                helper.make_node("Identity", ["weight_t"], ["copy"]),
            ],
            "shared_transpose",
            [helper.make_tensor_value_info("x", 1, [1, 3, 7])],
            [helper.make_tensor_value_info("y", 1, [1, 3, 5])],
            initializer=[numpy_helper.from_array(np.ones((5, 7), dtype=np.float32), "weight")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])

        optimized = olc.optimize_model_for_cuda(model)

        self.assertEqual(
            [node.op_type for node in optimized.graph.node], ["Transpose", "MatMul", "Identity"]
        )

    def test_keeps_transpose_captured_by_subgraph(self):
        branches = [
            helper.make_graph(
                [helper.make_node("Identity", ["weight_t"], [f"{name}_value"])],
                name,
                [],
                [helper.make_tensor_value_info(f"{name}_value", 1, [7, 5])],
            )
            for name in ("then", "else")
        ]
        graph = helper.make_graph(
            [
                helper.make_node("Transpose", ["weight"], ["weight_t"], perm=[1, 0]),
                helper.make_node("MatMul", ["x", "weight_t"], ["y"]),
                helper.make_node(
                    "If",
                    ["condition"],
                    ["copy"],
                    then_branch=branches[0],
                    else_branch=branches[1],
                ),
            ],
            "captured_transpose",
            [
                helper.make_tensor_value_info("x", 1, [1, 3, 7]),
                helper.make_tensor_value_info("condition", 9, []),
            ],
            [
                helper.make_tensor_value_info("y", 1, [1, 3, 5]),
                helper.make_tensor_value_info("copy", 1, [7, 5]),
            ],
            initializer=[numpy_helper.from_array(np.ones((5, 7), dtype=np.float32), "weight")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])

        optimized = olc.optimize_model_for_cuda(model)

        self.assertEqual(
            [node.op_type for node in optimized.graph.node], ["Transpose", "MatMul", "If"]
        )


if __name__ == "__main__":
    unittest.main()
