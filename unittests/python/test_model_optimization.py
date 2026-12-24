# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for CUDA-specific model graph rewrites."""

import importlib.util
import unittest

import numpy as np
from onnx_light.onnx_lib import helper, numpy_helper

import onnx_light_cuda as olc

FLOAT16 = 10


def _has_cuda_device():
    if importlib.util.find_spec("onnx_light_cuda.onnx_py._cudaregister") is None:
        return False
    return olc.device_count() > 0


def decoder_block(residual_shape=(1, 3, 8), shared=()):
    """Builds a decomposed fp16 RMSNorm, GQA attention with past cache and SwiGLU."""

    def node(op, inputs, outputs, **attrs):
        return helper.make_node(op, inputs.split(), outputs.split(), **attrs)

    nodes = [
        node("Add", "x residual", "sum"),
        node("Cast", "sum", "sum_f", to=1),
        node("Pow", "sum_f two", "square"),
        node("ReduceMean", "square axes", "mean"),
        node("Add", "mean eps", "variance"),
        node("Sqrt", "variance", "root"),
        node("Div", "sum_f root", "normalized_f"),
        node("Cast", "normalized_f", "normalized", to=FLOAT16),
        node("Mul", "normalized weight", "norm"),
        node("Mul", "norm sum", "block"),
    ]
    for name in ("k", "v"):
        nodes += [
            node("Concat", f"past_{name} {name}", f"concat_{name}", axis=2),
            node("Identity", f"concat_{name}", f"present_{name}"),
            node("Unsqueeze", f"concat_{name} unsqueeze_axes", f"unsqueezed_{name}"),
            node("Tile", f"unsqueezed_{name} repeats", f"tiled_{name}"),
            node("Reshape", f"tiled_{name} heads", f"repeated_{name}"),
        ]
    nodes += [
        node("Transpose", "repeated_k", "keys_t", perm=[0, 1, 3, 2]),
        node("MatMul", "q keys_t", "scores"),
        node("Mul", "scores scale", "scaled"),
        node("Add", "scaled mask", "masked"),
        node("Cast", "masked", "masked_f", to=1),
        node("Softmax", "masked_f", "probabilities_f", axis=-1),
        node("Cast", "probabilities_f", "probabilities", to=FLOAT16),
        node("MatMul", "probabilities repeated_v", "attention"),
        node("Cast", "gate", "gate_f", to=1),
        node("Sigmoid", "gate_f", "sigmoid"),
        node("Mul", "gate_f sigmoid", "silu_f"),
        node("Cast", "silu_f", "silu", to=FLOAT16),
        node("Mul", "silu up", "activated"),
    ]
    past, sequence = 4, 3
    inputs = {
        "x": [1, sequence, 8],
        "residual": list(residual_shape),
        "q": [1, 4, sequence, 2],
        "k": [1, 2, sequence, 2],
        "v": [1, 2, sequence, 2],
        "past_k": [1, 2, past, 2],
        "past_v": [1, 2, past, 2],
        "mask": [1, 1, sequence, past + sequence],
        "gate": [1, sequence, 6],
        "up": [1, sequence, 6],
    }
    initializers = {
        "two": np.array(2, dtype=np.float32),
        "axes": np.array([-1], dtype=np.int64),
        "eps": np.array(1e-6, dtype=np.float32),
        "weight": np.linspace(0.5, 1.5, 8).astype(np.float16),
        "unsqueeze_axes": np.array([2], dtype=np.int64),
        "repeats": np.array([1, 1, 2, 1, 1], dtype=np.int64),
        "heads": np.array([0, 4, -1, 2], dtype=np.int64),
        "scale": np.array(0.7, dtype=np.float16),
    }
    outputs = ["block", "present_k", "present_v", "attention", "activated", *shared]
    graph = helper.make_graph(
        nodes,
        "decoder_block",
        [helper.make_tensor_value_info(name, FLOAT16, shape) for name, shape in inputs.items()],
        [helper.make_empty_tensor_value_info(name) for name in outputs],
        initializer=[
            numpy_helper.from_array(value, name) for name, value in initializers.items()
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    return model, inputs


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

    def test_fuses_decomposed_decoder_block(self):
        model, _ = decoder_block()

        optimized = olc.optimize_model_for_cuda(model)

        nodes = {node.op_type: node for node in optimized.graph.node}
        self.assertEqual(
            sorted(nodes), ["Attention", "Mul", "SkipSimplifiedLayerNormalization", "SwiGLU"]
        )
        norm = nodes["SkipSimplifiedLayerNormalization"]
        self.assertEqual(norm.domain, "onnx_light_cuda")
        self.assertEqual(list(norm.input), ["x", "residual", "weight"])
        self.assertEqual(list(norm.output), ["norm", "", "", "sum"])
        attention = nodes["Attention"]
        self.assertEqual(attention.domain, "onnx_light_cuda")
        self.assertEqual(list(attention.input), ["q", "k", "v", "mask", "past_k", "past_v"])
        self.assertEqual(list(attention.output), ["attention", "present_k", "present_v"])
        attributes = {a.name: helper.get_attribute_value(a) for a in attention.attribute}
        self.assertEqual(attributes["kv_repeats"], 2)
        self.assertEqual(attributes["kv_repeated_shape"], [4, 2, 2])
        self.assertAlmostEqual(attributes["scale"], float(np.float16(0.7)))
        self.assertEqual(list(nodes["SwiGLU"].input), ["gate", "up"])
        self.assertIn("onnx_light_cuda", [item.domain for item in optimized.opset_import])
        self.assertEqual(len(model.graph.node), 33)

    def test_keeps_decoder_block_intermediates_used_elsewhere(self):
        model, _ = decoder_block(shared=("mean", "probabilities", "sigmoid", "concat_k"))

        optimized = olc.optimize_model_for_cuda(model)

        types = [node.op_type for node in optimized.graph.node]
        for op in ("Attention", "SwiGLU", "SkipSimplifiedLayerNormalization"):
            self.assertNotIn(op, types)
        self.assertIn("Identity", types)
        self.assertEqual(types.count("Softmax"), 1)

    def test_rms_without_residual_trims_skip_outputs(self):
        model, _ = decoder_block()
        graph = model.graph
        nodes = [
            node for node in graph.node if node.op_type != "Mul" or node.output[0] != "block"
        ]
        del graph.node[:]
        graph.node.extend(nodes)
        graph.output[0].name = "norm"

        optimized = olc.optimize_model_for_cuda(model)

        norm = next(
            node
            for node in optimized.graph.node
            if node.op_type == "SkipSimplifiedLayerNormalization"
        )
        self.assertEqual(list(norm.output), ["norm"])

    @unittest.skipUnless(_has_cuda_device(), "No CUDA device available.")
    def test_fused_decoder_block_matches_decomposed_graph(self):
        from onnx_light.onnx_py._onnxpykernels import runtime

        for residual_shape in ((1, 3, 8), (1, 1, 8)):
            with self.subTest(residual_shape=residual_shape):
                model, inputs = decoder_block(residual_shape)
                rng = np.random.default_rng(0)
                feeds = {
                    name: rng.standard_normal(shape).astype(np.float16)
                    for name, shape in inputs.items()
                }
                feeds["mask"] = np.where(rng.random(inputs["mask"]) < 0.3, -60000, 0).astype(
                    np.float16
                )
                results = []
                for candidate in (model, olc.optimize_model_for_cuda(model)):
                    context = olc.make_runtime_context(opset=18, allow_host_tensors=True)
                    for tensor in candidate.graph.initializer:
                        array = numpy_helper.to_array(tensor)
                        value = (
                            runtime.tensor_from_proto(tensor)
                            if array.dtype == np.int64
                            else olc.to_device(context, array, tensor.name)
                        )
                        context.put(tensor.name, value, "initializer")
                    for name, array in feeds.items():
                        context.put(name, olc.to_device(context, array, name), "input")
                    runtime.RuntimeSession(candidate).run(context)
                    results.append(
                        [olc.to_host(context.get(v.name)) for v in candidate.graph.output]
                    )
                for expected, actual in zip(*results, strict=True):
                    np.testing.assert_allclose(
                        actual.astype(np.float32), expected.astype(np.float32), atol=4e-3
                    )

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
                helper.make_node("Neg", ["residual"], ["z"]),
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
