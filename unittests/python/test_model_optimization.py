# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for CUDA-specific model graph rewrites."""

import unittest

import numpy as np
from onnx_light.onnx_lib import helper, numpy_helper

import onnx_light_cuda as olc


class TestModelOptimization(unittest.TestCase):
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
