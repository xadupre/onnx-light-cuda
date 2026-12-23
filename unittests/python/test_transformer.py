# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Numerical tests for CUDA transformer kernels; no CPU data-kernel fallback."""

import unittest

import ml_dtypes
import numpy as np
from onnx_light.onnx.helper import np_dtype_to_tensor_dtype
from onnx_light.onnx_lib import helper, numpy_helper
from onnx_light.onnx_py._onnxpykernels import runtime

import onnx_light_cuda as olc

DTYPES = (np.float16, np.float32, ml_dtypes.bfloat16)


@unittest.skipIf(olc.device_count() == 0, "No CUDA device available.")
class TestTransformer(unittest.TestCase):
    def run_op(
        self,
        op,
        feeds,
        outputs=("y",),
        domain="",
        host=(),
        device_index=0,
        opset=24,
        arena=None,
        **attrs,
    ):
        context = olc.make_runtime_context(
            device_index=device_index, opset=opset, arena=arena, allow_host_tensors=True
        )
        olc.set_kernel_usage_recording(context, True)
        inputs = [
            helper.make_tensor_value_info(name, np_dtype_to_tensor_dtype(x.dtype), x.shape)
            for name, x in feeds.items()
        ]
        node = helper.make_node(op, list(feeds), list(outputs), domain=domain, **attrs)
        graph = helper.make_graph([node], "cuda_test", inputs, [])
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", opset),
                helper.make_opsetid("com.microsoft", 1),
                helper.make_opsetid("intermediate", 1),
                helper.make_opsetid("onnx_light_cuda", 1),
            ],
        )
        for name, array in feeds.items():
            tensor = (
                runtime.tensor_from_proto(numpy_helper.from_array(array, name))
                if name in host
                else olc.to_device(context, array, name)
            )
            context.put(name, tensor, "input")
        # Declaring outputs keeps their storage live after the execution plan.
        for name in outputs:
            if name:
                model.graph.output.append(helper.make_empty_tensor_value_info(name))
        session = runtime.RuntimeSession(model)
        session.run(context)
        result = []
        for name in outputs:
            if name:
                tensor = context.get(name)
                self.assertEqual(tensor.device, f"GPU{device_index}")
                result.append(olc.to_host(tensor))
        self.assertEqual(olc.used_kernel_names(context), [f"onnx_light_cuda::{op}"])
        return result

    def close(self, actual, expected, dtype):
        tol = 3e-2 if dtype == ml_dtypes.bfloat16 else 3e-3 if dtype == np.float16 else 2e-5
        self.assertEqual(actual.dtype, np.dtype(dtype))
        np.testing.assert_allclose(
            actual.astype(np.float32), expected.astype(np.float32), rtol=tol, atol=tol
        )

    def test_matmul_and_empty_contraction(self):
        rng = np.random.default_rng(42)
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                a = rng.normal(size=(2, 3, 7)).astype(dtype)
                b = rng.normal(size=(7, 5)).astype(dtype)
                (y,) = self.run_op("MatMul", {"a": a, "b": b})
                self.close(y, a.astype(np.float32) @ b.astype(np.float32), dtype)
                (y,) = self.run_op(
                    "MatMul",
                    {"a": np.empty((2, 0), dtype=dtype), "b": np.empty((0, 3), dtype=dtype)},
                )
                np.testing.assert_array_equal(y, np.zeros((2, 3), dtype=dtype))

    def test_matmul_with_transposed_weight(self):
        rng = np.random.default_rng(42)
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                a = rng.normal(size=(2, 3, 7)).astype(dtype)
                b = rng.normal(size=(5, 7)).astype(dtype)
                (y,) = self.run_op(
                    "MatMulTransposedB", {"a": a, "b": b}, domain="onnx_light_cuda"
                )
                self.close(y, a.astype(np.float32) @ b.astype(np.float32).T, dtype)

    def test_matmul_nbits_symmetric_blocks(self):
        rng = np.random.default_rng(42)
        for dtype in DTYPES:
            for bits in (2, 4, 8):
                for n, shape in (
                    (5, (2, 1, 32)),
                    (5, (2, 3, 35)),
                    (5, (2, 0, 35)),
                    (32000, (2, 1, 35)),
                ):
                    with self.subTest(dtype=dtype, bits=bits, n=n, shape=shape):
                        k = shape[-1]
                        blocks = (k + 31) // 32
                        a = rng.normal(size=shape).astype(dtype)
                        codes = rng.integers(0, 1 << bits, (n, blocks, 32), dtype=np.uint8)
                        per_byte = 8 // bits
                        shifts = np.arange(per_byte, dtype=np.uint8) * bits
                        b = np.bitwise_or.reduce(
                            codes.reshape(n, blocks, -1, per_byte) << shifts, axis=-1
                        )
                        zero = 1 << (bits - 1)
                        scales = (rng.uniform(0.125, 1, (n, blocks)) / zero).astype(dtype)
                        signed = codes.astype(np.float64) - zero
                        dense = signed * scales.astype(np.float64)[..., None]
                        dense = dense.reshape(n, -1)[:, :k]
                        (y,) = self.run_op(
                            "MatMulNBits",
                            {"a": a, "b": b, "scales": scales.ravel()},
                            domain="com.microsoft",
                            K=k,
                            N=n,
                            bits=bits,
                            block_size=32,
                        )
                        expected = (a.astype(np.float64) @ dense.T).astype(dtype)
                        self.close(y, expected, dtype)

    def test_matmul_nbits_rejects_unsupported_inputs(self):
        feeds = {
            "a": np.ones((1, 33), dtype=np.float16),
            "b": np.zeros((2, 2, 16), dtype=np.uint8),
            "scales": np.ones(4, dtype=np.float16),
        }
        attrs = {"K": 33, "N": 2, "bits": 4, "block_size": 32}
        cases = (
            (feeds, {"bits": 3}, "requires bits=2, 4 or 8"),
            (feeds, {"block_size": 16}, "requires block_size=32"),
            ({**feeds, "b": feeds["b"][:, :1]}, {}, "B must be UINT8 with shape"),
            (
                {**feeds, "scales": feeds["scales"][:-1]},
                {},
                "scales must have A's type and shape",
            ),
            (
                {**feeds, "zero_points": np.zeros(2, dtype=np.uint8)},
                {},
                "does not support zero_points",
            ),
        )
        for inputs, overrides, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.run_op("MatMulNBits", inputs, domain="com.microsoft", **(attrs | overrides))

    def test_attention_matmul_batches_and_broadcasting(self):
        rng = np.random.default_rng(42)
        a = rng.normal(size=(2, 3, 5, 7)).astype(np.float32)
        b = rng.normal(size=(2, 3, 7, 4)).astype(np.float32)
        for right in (b, b[:, :1], b[0, 0]):
            with self.subTest(shape=right.shape):
                (y,) = self.run_op("MatMul", {"a": a, "b": right})
                self.close(y, a @ right, np.float32)

    def test_decoder_math(self):
        rng = np.random.default_rng(42)
        for dtype in DTYPES:
            x = rng.normal(size=(2, 3, 257)).astype(dtype)
            xf = x.astype(np.float32)
            for op, reference in (
                ("Sqrt", np.sqrt),
                ("Cos", np.cos),
                ("Sin", np.sin),
                ("Neg", np.negative),
            ):
                with self.subTest(op=op, dtype=dtype):
                    source = np.abs(x) if op == "Sqrt" else x
                    (y,) = self.run_op(op, {"x": source})
                    self.close(y, reference(source.astype(np.float32)), dtype)
            for axes, keepdims in (([-1], True), ([0, -1], False)):
                a = np.array(axes, dtype=np.int64)
                (y,) = self.run_op("ReduceMean", {"x": x, "axes": a}, keepdims=int(keepdims))
                self.close(y, xf.mean(axis=tuple(axes), keepdims=keepdims), dtype)
            for axis in (-1, 1):
                logits = (x + 80).astype(dtype)
                values = logits.astype(np.float32)
                expected = np.exp(values - values.max(axis=axis, keepdims=True))
                expected /= expected.sum(axis=axis, keepdims=True)
                (y,) = self.run_op("Softmax", {"x": logits}, axis=axis)
                self.close(y, expected, dtype)

        x = np.empty((2, 0, 3), dtype=np.float32)
        (y,) = self.run_op("ReduceMean", {"x": x, "axes": np.array([1], dtype=np.int64)})
        np.testing.assert_array_equal(y, np.full((2, 1, 3), np.nan))

    def test_decoder_range_where_and_tile(self):
        for start, limit, delta, expected in (
            (9, -1, -3, [9, 6, 3, 0]),
            (9, -1, 1, []),
            (-(2**63), 2**63 - 1, 2**63 - 1, [-(2**63), -1, 2**63 - 2]),
        ):
            feeds = {
                name: np.array(value, dtype=np.int64)
                for name, value in zip(
                    ("start", "limit", "delta"), (start, limit, delta), strict=True
                )
            }
            (y,) = self.run_op("Range", feeds, host=("limit",))
            np.testing.assert_array_equal(y, np.array(expected, dtype=np.int64))
        with self.assertRaisesRegex(ValueError, "Range delta must not be zero"):
            self.run_op(
                "Range",
                {name: np.array(0, dtype=np.int64) for name in ("start", "limit", "delta")},
            )

        mask = np.array([[True], [False]])
        x = np.array([2**54 + 1, -3, 42], dtype=np.int64)
        z = np.array(-1, dtype=np.int64)
        (y,) = self.run_op("Where", {"mask": mask, "x": x, "z": z})
        np.testing.assert_array_equal(y, np.where(mask, x, z))

        x = np.arange(6, dtype=np.float32).reshape(2, 1, 3)
        for repeats in ((1, 3, 2), (1, 0, 2)):
            (y,) = self.run_op(
                "Tile", {"x": x, "repeats": np.array(repeats, dtype=np.int64)}, host=("repeats",)
            )
            np.testing.assert_array_equal(y, np.tile(x, repeats))

    def test_decoder_slice_and_half_rotary(self):
        x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        (y,) = self.run_op(
            "Slice",
            {
                "x": x,
                "starts": np.array([-1, 1], dtype=np.int32),
                "ends": np.array([np.iinfo(np.int32).min, 4], dtype=np.int32),
                "axes": np.array([1, -1], dtype=np.int32),
                "steps": np.array([-1, 2], dtype=np.int32),
            },
            host=("axes", "steps"),
        )
        np.testing.assert_array_equal(y, x[:, ::-1, 1:4:2])

        rng = np.random.default_rng(42)
        for dtype in DTYPES:
            x = rng.normal(size=(2, 3, 5, 8)).astype(dtype)
            cos = rng.normal(size=(2, 1, 5, 8)).astype(dtype)
            sin = rng.normal(size=(1, 1, 5, 8)).astype(dtype)
            left, right = np.split(x, 2, axis=-1)
            rotated = np.concatenate((-right, left), axis=-1)
            (y,) = self.run_op(
                "HalfRotaryEmbedding", {"x": x, "cos": cos, "sin": sin}, domain="intermediate"
            )
            expected = (x * cos).astype(dtype) + (rotated * sin).astype(dtype)
            np.testing.assert_array_equal(y, expected)

    def test_prefill_and_decode_with_dynamic_causal_mask(self):
        def node(op, inputs, output, **attrs):
            return helper.make_node(op, inputs.split(), [output], **attrs)

        nodes = [
            node("Concat", "past current", "present", axis=2),
            node("Shape", "past", "past_shape"),
            node("Shape", "present", "present_shape"),
            node("Gather", "past_shape axis", "past_len"),
            node("Gather", "present_shape axis", "total_len"),
            node("Range", "past_len total_len one", "query"),
            node("Range", "zero total_len one", "key"),
            node("Unsqueeze", "query axes", "query_column"),
            node("LessOrEqual", "key query_column", "visible"),
            node("Where", "visible unmasked masked", "mask"),
            node("Softmax", "mask", "weights", axis=-1),
            node("MatMul", "weights present", "y"),
        ]
        controls = {"axis": 2, "one": 1, "zero": 0, "axes": [1]}
        graph = helper.make_graph(
            nodes,
            "dynamic_causal_mask",
            [
                helper.make_empty_tensor_value_info(name)
                for name in ("past", "current", "unmasked", "masked")
            ],
            [helper.make_empty_tensor_value_info(name) for name in ("present", "y")],
            initializer=[
                numpy_helper.from_array(np.array(value, dtype=np.int64), name)
                for name, value in controls.items()
            ],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 24)])
        session = runtime.RuntimeSession(model)
        context = olc.make_runtime_context(opset=24, allow_host_tensors=True)
        olc.set_kernel_usage_recording(context, True)
        for name, value in (("unmasked", 0), ("masked", -np.inf)):
            context.put(name, olc.to_device(context, np.array(value, dtype=np.float32)), "input")
        for offset, length in ((0, 3), (3, 1)):
            values = np.arange(2 * (offset + length), dtype=np.float32).reshape(1, 1, -1, 2)
            past, current = np.split(values, [offset], axis=2)
            for name, array in (("past", past), ("current", current)):
                context.put(name, olc.to_device(context, array), "input")
            session.run(context)
            present, y = (context.get(name) for name in ("present", "y"))
            self.assertEqual(present.device, "GPU0")
            self.assertEqual(y.device, "GPU0")
            np.testing.assert_array_equal(olc.to_host(present), values)
            counts = np.arange(1, offset + length + 1)[None, None, :, None]
            expected = np.cumsum(values, axis=2) / counts
            np.testing.assert_allclose(olc.to_host(y), expected[:, :, offset:])
        for op in ("Concat", "Gather", "Range", "Where", "Softmax", "MatMul"):
            self.assertIn(f"onnx_light_cuda::{op}", olc.used_kernel_names(context))

    @unittest.skipIf(olc.device_count() < 2, "Two CUDA devices required.")
    def test_matmul_switches_devices_on_same_thread(self):
        a = np.arange(21, dtype=np.float32).reshape(3, 7)
        b = np.arange(35, dtype=np.float32).reshape(7, 5)
        for device in (0, 1, 0):
            with self.subTest(device=device):
                (y,) = self.run_op("MatMul", {"a": a, "b": b}, device_index=device)
                np.testing.assert_array_equal(y, a @ b)

    def test_sigmoid_and_broadcast_mul(self):
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                x = np.linspace(-8, 8, 24).reshape(2, 3, 4).astype(dtype)
                (y,) = self.run_op("Sigmoid", {"x": x})
                self.close(y, 1 / (1 + np.exp(-x.astype(np.float32))), dtype)
                b = np.array([0.5, -1, 0, 2], dtype=dtype)
                (y,) = self.run_op("Mul", {"a": x, "b": b})
                self.close(y, x.astype(np.float32) * b.astype(np.float32), dtype)
                (y,) = self.run_op("Mul", {"a": np.empty((0, 4), dtype=dtype), "b": b})
                self.assertEqual(y.shape, (0, 4))

    def test_broadcast_add(self):
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                a = np.arange(6).reshape(2, 3, 1).astype(dtype)
                b = np.array([0.5, -1, 0, 2], dtype=dtype)
                (y,) = self.run_op("Add", {"a": a, "b": b}, domain="ai.onnx")
                np.testing.assert_array_equal(y, a.astype("float32") + b.astype("float32"))
                self.assertEqual(y.dtype, np.dtype(dtype))
                (y,) = self.run_op("Add", {"a": a[:, :0], "b": b})
                self.assertEqual(y.shape, (2, 0, 4))

    def test_row_bias_add_on_either_side(self):
        rng = np.random.default_rng(42)
        for dtype in DTYPES:
            data = rng.normal(size=(2, 3, 259)).astype(dtype)
            bias = rng.normal(size=(1, 259)).astype(dtype)
            expected = (data.astype(np.float32) + bias.astype(np.float32)).astype(dtype)
            for left, right in ((data, bias), (bias, data)):
                with self.subTest(dtype=dtype, left=left.shape):
                    (actual,) = self.run_op("Add", {"a": left, "b": right})
                    np.testing.assert_array_equal(actual, expected)

    def test_add_rejects_legacy_axis_broadcasting(self):
        a = np.zeros((2, 2), dtype=np.float32)
        b = np.array([10, 20], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Add requires ONNX opset 7 or later"):
            self.run_op("Add", {"a": a, "b": b}, opset=6, broadcast=1, axis=0)
        (y,) = self.run_op("Add", {"a": a, "b": b}, opset=7)
        np.testing.assert_array_equal(y, [[10, 20], [10, 20]])

    def test_broadcast_add_repeated_attention_mask(self):
        rng = np.random.default_rng(42)
        for dtype in DTYPES:
            data = rng.normal(size=(2, 4, 17, 31)).astype(dtype)
            for shape in ((1, 1, 17, 31), (2, 1, 17, 31)):
                mask = rng.normal(size=shape).astype(dtype)
                expected = (data.astype(np.float32) + mask.astype(np.float32)).astype(dtype)
                for left, right in ((data, mask), (mask, data)):
                    with self.subTest(dtype=dtype, shape=shape, left=left.shape):
                        (actual,) = self.run_op("Add", {"a": left, "b": right})
                        np.testing.assert_array_equal(actual, expected)

    def test_binary_arithmetic(self):
        for dtype in (*DTYPES, np.float64):
            a = np.array([[-5], [6]], dtype=dtype)
            b = np.array([-3, 2], dtype=dtype)
            for name, result in (
                ("Sub", [[-2, -7], [9, 4]]),
                ("Div", [[5 / 3, -2.5], [-2, 3]]),
                ("PRelu", [[15, -10], [6, 6]]),
            ):
                with self.subTest(op=name, dtype=dtype):
                    left = np.broadcast_to(a, (2, 2)) if name == "PRelu" else a
                    (y,) = self.run_op(name, {"a": left, "b": b})
                    if dtype == np.float64:
                        np.testing.assert_array_equal(y, np.asarray(result, dtype=dtype))
                    else:
                        self.close(y, np.array(result), dtype)
        a = np.array([[-5], [7]], dtype=np.int64)
        b = np.array([-3, 2], dtype=np.int64)
        (y,) = self.run_op("Div", {"a": a, "b": b})
        np.testing.assert_array_equal(y, [[1, -2], [-2, 3]])
        (y,) = self.run_op("Mod", {"a": a, "b": b})
        np.testing.assert_array_equal(y, np.mod(a, b))
        (y,) = self.run_op("Mod", {"a": a, "b": b}, fmod=1)
        np.testing.assert_array_equal(y, np.fmod(a, b))
        for name in ("Div", "Mod"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "zero divisor"):
                self.run_op(name, {"a": a, "b": np.zeros_like(b)})

    def test_device_errors_are_deferred_with_the_native_arena(self):
        nodes = [
            helper.make_node("Div", ["a", "b"], ["q"]),
            helper.make_node("Gather", ["x", "i"], ["g"]),
        ]
        feeds = {
            "a": np.array([6, 7], dtype=np.int64),
            "b": np.array([3, 0], dtype=np.int64),
            "x": np.ones((3, 2), dtype=np.float32),
            "i": np.array([3], dtype=np.int64),
        }
        model = helper.make_model(
            helper.make_graph(nodes, "errors", [], [helper.make_empty_tensor_value_info("q")]),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        for arena in (None, olc.CudaArena()):
            with self.subTest(native=arena is None):
                context = olc.make_runtime_context(arena=arena)
                for name, array in feeds.items():
                    context.put(name, olc.to_device(context, array, name), "input")
                session = runtime.RuntimeSession(model)
                if arena is not None:
                    with self.assertRaisesRegex(ValueError, "zero divisor"):
                        session.run(context)
                    continue
                session.run(context)  # does not wait for the kernels
                with self.assertRaisesRegex(ValueError, "Gather index out of bounds"):
                    olc.synchronize()
                # Reported errors are cleared.
                olc.synchronize()
                context.put(
                    "i", olc.to_device(context, np.array([2], dtype=np.int64), "i"), "input"
                )
                session.run(context)
                with self.assertRaisesRegex(ValueError, "zero divisor"):
                    olc.to_host(context.get("q"))
                olc.synchronize()
                # An error in one context is reported when reading another one.
                session.run(context)
                other = olc.make_runtime_context()
                clean = olc.to_device(other, np.ones(2, dtype=np.float32), "clean")
                with self.assertRaisesRegex(ValueError, "zero divisor"):
                    olc.to_host(clean)
                olc.synchronize()
                # An error survives the context that recorded it.
                session.run(context)
                del context
                with self.assertRaisesRegex(ValueError, "zero divisor"):
                    olc.to_host(clean)
                olc.synchronize()

    def test_binary_mixed_pow_and_floating_mod(self):
        a = np.array([[2**54 + 1], [-3]], dtype=np.int64)
        b = np.array([0, 1, 2], dtype=np.uint8)
        (y,) = self.run_op("Pow", {"a": a, "b": b})
        np.testing.assert_array_equal(y, np.power(a, b))
        self.assertEqual(y.dtype, a.dtype)
        a = np.array([2, 9], dtype=np.float64)
        b = np.array([[0.5], [2]], dtype=np.float16)
        (y,) = self.run_op("Pow", {"a": a, "b": b})
        np.testing.assert_allclose(y, np.power(a, b), rtol=1e-14)
        a = np.array([[-3.5], [-0.0], [1]], dtype=np.float32)
        b = np.array([-2, 2, np.inf], dtype=np.float32)
        for opset, fmod, reference in ((24, 1, np.fmod), (28, 0, np.mod)):
            with self.subTest(opset=opset, fmod=fmod):
                (y,) = self.run_op("Mod", {"a": a, "b": b}, opset=opset, fmod=fmod)
                expected = reference(a, b)
                np.testing.assert_array_equal(y, expected)
                np.testing.assert_array_equal(np.signbit(y), np.signbit(expected))

    def test_pow_preserves_large_integer_exponent_parity(self):
        for base_type, exponent_type, limit in (
            (np.float32, np.int32, 2**24),
            (np.float64, np.int64, 2**53),
        ):
            with self.subTest(base_type=base_type, exponent_type=exponent_type):
                a = np.array([[-1], [-0.0]], dtype=base_type)
                b = np.array([limit, limit + 1, -(limit + 1)], dtype=exponent_type)
                (y,) = self.run_op("Pow", {"a": a, "b": b})
                expected = np.array([[1, -1, -1], [0, -0.0, -np.inf]], dtype=base_type)
                np.testing.assert_array_equal(y, expected)
                np.testing.assert_array_equal(np.signbit(y), np.signbit(expected))

    def test_pow_preserves_int64_base_with_float_exponent_one(self):
        a = np.array([[2**54 + 1], [np.iinfo(np.int64).max]], dtype=np.int64)
        b = np.array([1.0, 0.0], dtype=np.float32)
        (y,) = self.run_op("Pow", {"a": a, "b": b})
        np.testing.assert_array_equal(y, np.column_stack((a, np.ones_like(a))))

    def test_binary_comparisons_and_logic(self):
        a = np.array([[2**63 - 2], [2**63 - 1]], dtype=np.uint64)
        b = np.array([2**63 - 2, 2**63 - 1], dtype=np.uint64)
        for op, reference in (
            ("Equal", np.equal),
            ("Less", np.less),
            ("LessOrEqual", np.less_equal),
            ("Greater", np.greater),
            ("GreaterOrEqual", np.greater_equal),
        ):
            with self.subTest(op=op):
                (y,) = self.run_op(op, {"a": a, "b": b})
                self.assertEqual(y.dtype, np.dtype(bool))
                np.testing.assert_array_equal(y, reference(a, b))
        a = np.array([[False], [True]])
        b = np.array([False, True])
        for op, reference in (
            ("And", np.logical_and),
            ("Or", np.logical_or),
            ("Xor", np.logical_xor),
        ):
            with self.subTest(op=op):
                (y,) = self.run_op(op, {"a": a, "b": b})
                np.testing.assert_array_equal(y, reference(a, b))

    def test_binary_bitwise_and_gated(self):
        a = np.array([[-128], [63]], dtype=np.int8)
        b = np.array([1, 2, 8, -1], dtype=np.int8)
        for op, reference in (
            ("BitwiseAnd", np.bitwise_and),
            ("BitwiseOr", np.bitwise_or),
            ("BitwiseXor", np.bitwise_xor),
        ):
            with self.subTest(op=op):
                (y,) = self.run_op(op, {"a": a, "b": b})
                np.testing.assert_array_equal(y, reference(a, b))
        for direction, expected in (
            ("RIGHT", [[-64, -32, -1, -1], [31, 15, 0, 0]]),
            ("LEFT", [[0, 0, 0, 0], [126, -4, 0, 0]]),
        ):
            with self.subTest(direction=direction):
                (y,) = self.run_op("BitShift", {"a": a, "b": b}, direction=direction, opset=28)
                np.testing.assert_array_equal(y, expected)
        a = np.array([-1, 0, 2], dtype=np.float32)
        b = np.array([2, 3, -1], dtype=np.float32)
        (y,) = self.run_op("SwiGLU", {"a": a, "b": b}, alpha=0.5, opset=28)
        np.testing.assert_allclose(y, (a / (1 + np.exp(-0.5 * a))) * b, rtol=2e-6)
        (y,) = self.run_op("GeGLU", {"a": a, "b": b}, approximate="tanh", opset=29)
        expected = 0.5 * a * (1 + np.tanh(np.sqrt(2 / np.pi) * (a + 0.044715 * a**3))) * b
        np.testing.assert_allclose(y, expected, rtol=2e-6)

    def test_cuda_swiglu_preserves_primitive_rounding_with_broadcast(self):
        rng = np.random.default_rng(42)
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                gate = rng.uniform(-12, 12, (2, 1, 23)).astype(dtype)
                up = rng.normal(size=(1, 3, 23)).astype(dtype)
                (sigmoid,) = self.run_op("Sigmoid", {"x": gate})
                (silu,) = self.run_op("Mul", {"a": gate, "b": sigmoid})
                (expected,) = self.run_op("Mul", {"a": silu, "b": up})
                (actual,) = self.run_op("SwiGLU", {"a": gate, "b": up}, domain="onnx_light_cuda")
                np.testing.assert_array_equal(actual, expected)

    def test_gather_transpose_expand(self):
        indices = np.array([[2, -1], [0, 1]], dtype=np.int64)
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                x = np.arange(24).reshape(2, 3, 4).astype(dtype)
                (y,) = self.run_op("Gather", {"x": x, "indices": indices}, axis=-2)
                np.testing.assert_array_equal(y, np.take(x, indices, axis=-2))
                (y,) = self.run_op("Transpose", {"x": x}, perm=[2, 0, 1])
                np.testing.assert_array_equal(y, x.transpose(2, 0, 1))
                (y,) = self.run_op(
                    "Expand",
                    {"x": x[:1, :1], "shape": np.array([2, 3, 4], dtype=np.int64)},
                    host=("shape",),
                )
                np.testing.assert_array_equal(y, np.broadcast_to(x[:1, :1], (2, 3, 4)))

    def test_transpose_2d_element_sizes(self):
        for dtype in (*DTYPES, np.bool_, np.int64, np.float64):
            with self.subTest(dtype=dtype):
                x = (np.arange(33 * 37).reshape(33, 37) % 17).astype(dtype)
                (y,) = self.run_op("Transpose", {"x": x}, perm=[1, 0])
                np.testing.assert_array_equal(y, x.T)

    def test_gather_rejects_invalid_indices(self):
        with self.assertRaisesRegex(ValueError, "index out of bounds"):
            self.run_op(
                "Gather",
                {"x": np.ones((3, 2), dtype=np.float32), "i": np.array([3], dtype=np.int64)},
            )

    def test_cast_and_expand_mask(self):
        x = np.array([[[0, -1, 2]]], dtype=np.int64)
        (mask,) = self.run_op("Cast", {"x": x}, to=9)
        np.testing.assert_array_equal(mask, x != 0)
        (y,) = self.run_op(
            "Expand", {"x": mask, "shape": np.array([2, 4, 3], dtype=np.int64)}, host=("shape",)
        )
        np.testing.assert_array_equal(y, np.broadcast_to(mask, (2, 4, 3)))

    def test_float_casts(self):
        for source in (*DTYPES, np.int64):
            for target in DTYPES:
                with self.subTest(source=source, target=target):
                    x = np.linspace(-2, 3, 35).astype(source)
                    (y,) = self.run_op(
                        "Cast", {"x": x}, to=np_dtype_to_tensor_dtype(np.dtype(target))
                    )
                    np.testing.assert_array_equal(y, x.astype(target))

    def test_shape_controls_and_device_views(self):
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                x = np.arange(8).reshape(2, 1, 4).astype(dtype)
                nodes = [
                    helper.make_node("Shape", ["x"], ["batch"], start=0, end=1),
                    helper.make_node("Slice", ["tail", "start", "end"], ["dims"]),
                    helper.make_node("Concat", ["batch", "dims"], ["shape"], axis=0),
                    helper.make_node("Expand", ["x", "shape"], ["expanded"]),
                    helper.make_node("Reshape", ["expanded", "flat"], ["matrix"]),
                    helper.make_node("Unsqueeze", ["matrix", "start"], ["unsqueezed"]),
                    helper.make_node("Squeeze", ["unsqueezed", "start"], ["y"]),
                ]
                graph = helper.make_graph(
                    nodes,
                    "shapes",
                    [
                        helper.make_tensor_value_info(
                            "x", np_dtype_to_tensor_dtype(x.dtype), x.shape
                        )
                    ],
                    [helper.make_empty_tensor_value_info("y")],
                    initializer=[
                        numpy_helper.from_array(np.array([3, 4, 5], dtype=np.int64), "tail"),
                        numpy_helper.from_array(np.array([0, -1], dtype=np.int64), "flat"),
                        numpy_helper.from_array(np.array([0], dtype=np.int64), "start"),
                        numpy_helper.from_array(np.array([2], dtype=np.int64), "end"),
                    ],
                )
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 24)])
                context = olc.make_runtime_context(opset=24, allow_host_tensors=True)
                session = runtime.RuntimeSession(model)
                for _ in range(2):
                    context.put("x", olc.to_device(context, x), "input")
                    session.run(context)
                    self.assertEqual(context.get("y").device, "GPU0")
                    np.testing.assert_array_equal(
                        olc.to_host(context.get("y")),
                        np.broadcast_to(x, (2, 3, 4)).reshape(2, 12),
                    )

    def test_no_cpu_data_fallback(self):
        with self.assertRaisesRegex(ValueError, "must reside on the context's GPU"):
            self.run_op("Sigmoid", {"x": np.ones((3,), dtype=np.float32)}, host=("x",))

    def test_rms_normalization_rounds_before_scaling(self):
        x = np.array([[0.1, -0.2, 0.3, -0.4], [2, 3, 5, 7]], dtype=np.float16)
        scale = np.array([0.75, 1.3, -1.7, 2.1], dtype=np.float16)
        xf = x.astype(np.float32)
        normalized = xf / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
        expected = normalized.astype(x.dtype) * scale

        (y,) = self.run_op("RMSNormalization", {"x": x, "scale": scale}, epsilon=1e-6)

        np.testing.assert_array_equal(y, expected)

    def test_skip_rms_normalization_uses_rounded_residual(self):
        x = np.array([[0.1, -0.2, 0.3, -0.4], [2, 3, 5, 7]], dtype=np.float16)
        skip = np.array([[0.2, -0.3, 1.3, 0.1], [-0.1, 0.2, -0.3, 0.4]], dtype=np.float16)
        gamma = np.array([0.75, 1.3, -1.7, 2.1], dtype=np.float16)
        bias = np.array([-0.3, 0.2, -0.7, 0.1], dtype=np.float16)
        for with_bias in (False, True):
            with self.subTest(with_bias=with_bias):
                feeds = {"x": x, "skip": skip, "gamma": gamma}
                if with_bias:
                    feeds["bias"] = bias
                expected_residual = (x + bias if with_bias else x) + skip
                residual32 = expected_residual.astype(np.float32)
                rms = np.sqrt(np.mean(residual32 * residual32, axis=-1, keepdims=True) + 1e-6)
                expected = (residual32 / rms * gamma).astype(np.float16)

                y, residual = self.run_op(
                    "SkipSimplifiedLayerNormalization",
                    feeds,
                    outputs=("y", "", "", "residual"),
                    domain="com.microsoft",
                    epsilon=1e-6,
                )

                np.testing.assert_array_equal(y, expected)
                np.testing.assert_array_equal(residual, expected_residual)

    def test_normalization_and_fused_residual(self):
        rng = np.random.default_rng(0)
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                x = rng.normal(size=(2, 3, 16)).astype(dtype)
                skip = rng.normal(size=x.shape).astype(dtype)
                gamma = rng.uniform(0.5, 1.5, size=16).astype(dtype)
                bias = rng.normal(size=16).astype(dtype)
                xf = x.astype(np.float32)
                scale = gamma.astype(np.float32)
                (y,) = self.run_op("RMSNormalization", {"x": x, "scale": gamma}, epsilon=1e-6)
                normalized = xf / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
                self.close(y, normalized.astype(dtype).astype(np.float32) * scale, dtype)
                y, mean, inv, residual = self.run_op(
                    "SkipSimplifiedLayerNormalization",
                    {"x": x, "skip": skip, "gamma": gamma, "bias": bias},
                    outputs=("y", "mean", "inv", "residual"),
                    domain="com.microsoft",
                    epsilon=1e-6,
                )
                if dtype == np.float32:
                    summed = xf + skip + bias
                else:
                    biased = (xf + bias.astype(np.float32)).astype(dtype).astype(np.float32)
                    summed = (biased + skip.astype(np.float32)).astype(dtype).astype(np.float32)
                expected_inv = 1 / np.sqrt(
                    np.mean(summed * summed, axis=-1, keepdims=True) + 1e-6
                )
                self.close(y, summed * expected_inv * scale, dtype)
                np.testing.assert_array_equal(residual, summed.astype(dtype))
                np.testing.assert_array_equal(mean, np.zeros((2, 3, 1), dtype=np.float32))
                np.testing.assert_allclose(inv, expected_inv, rtol=2e-6, atol=2e-6)

    def test_rotary_fp16_rounds_sine_product_before_fma(self):
        x = np.array([[[0.1, -0.2, 0.3, -0.4], [2, 3, 5, 7]]], dtype=np.float16)
        cos = np.array([[[0.75, 0.31], [0.6, 0.8]]], dtype=np.float16)
        sin = np.array([[[0.66, 0.95], [0.8, 0.6]]], dtype=np.float16)
        first, second = np.split(x, 2, axis=-1)
        rotated = np.concatenate((-second, first), axis=-1)
        sine_product = rotated * np.concatenate((sin, sin), axis=-1)
        cosine = np.concatenate((cos, cos), axis=-1).astype(np.float32)
        expected = (x.astype(np.float32) * cosine + sine_product.astype(np.float32)).astype(
            np.float16
        )

        (y,) = self.run_op("RotaryEmbedding", {"x": x, "cos": cos, "sin": sin}, num_heads=1)

        np.testing.assert_array_equal(y, expected)

    def test_rotary_both_layouts_and_interleaving(self):
        rng = np.random.default_rng(5)
        for dtype in DTYPES:
            for hf, interleaved in ((False, 0), (False, 1), (True, 0), (True, 1)):
                with self.subTest(dtype=dtype, heads_first=hf, interleaved=interleaved):
                    x = rng.normal(size=(2, 3, 2, 8)).astype(dtype)
                    cos = np.cos(rng.normal(size=(2, 3, 2))).astype(dtype)
                    sin = np.sin(rng.normal(size=(2, 3, 2))).astype(dtype)
                    xf = x.astype(np.float32)
                    a = xf[..., :4:2] if interleaved else xf[..., :2]
                    b = xf[..., 1:4:2] if interleaved else xf[..., 2:4]
                    c, s = cos.astype(np.float32)[:, :, None], sin.astype(np.float32)[:, :, None]
                    sine_real, sine_imag = b * s, a * s
                    if dtype == np.float16:
                        sine_real = sine_real.astype(dtype).astype(np.float32)
                        sine_imag = sine_imag.astype(dtype).astype(np.float32)
                    real, imag = a * c - sine_real, b * c + sine_imag
                    expected = xf.copy()
                    if interleaved:
                        expected[..., :4:2], expected[..., 1:4:2] = real, imag
                    else:
                        expected[..., :2], expected[..., 2:4] = real, imag
                    data = x.transpose(0, 2, 1, 3) if hf else x.reshape(2, 3, 16)
                    (y,) = self.run_op(
                        "RotaryEmbedding",
                        {"x": data, "cos": cos, "sin": sin},
                        num_heads=2,
                        rotary_embedding_dim=4,
                        interleaved=interleaved,
                    )
                    expected = (
                        expected.transpose(0, 2, 1, 3) if hf else expected.reshape(2, 3, 16)
                    )
                    self.close(y, expected, dtype)

    def test_full_fp16_rotary_with_distinct_batch_and_position_caches(self):
        rng = np.random.default_rng(42)
        batch, seq, heads, width = 2, 5, 3, 128
        x = rng.normal(size=(batch, seq, heads, width)).astype(np.float16)
        angles = rng.normal(size=(batch, seq, width // 2))
        cos, sin = np.cos(angles).astype(np.float16), np.sin(angles).astype(np.float16)
        a, b = np.split(x, 2, axis=-1)
        c, s = cos[:, :, None, :].astype(np.float64), sin[:, :, None, :]
        expected = np.concatenate(
            (a.astype(np.float64) * c + (-b * s), b.astype(np.float64) * c + (a * s)),
            axis=-1,
        ).astype(np.float16)
        for heads_first in (True, False):
            with self.subTest(heads_first=heads_first):

                def layout(tensor):
                    if heads_first:
                        return tensor.transpose(0, 2, 1, 3)
                    return tensor.reshape(batch, seq, heads * width)

                (y,) = self.run_op(
                    "RotaryEmbedding", {"x": layout(x), "cos": cos, "sin": sin}, num_heads=heads
                )
                np.testing.assert_array_equal(y, layout(expected))

    def test_attention_prefill_and_decode_with_gqa(self):
        rng = np.random.default_rng(4)
        for dtype in DTYPES:
            for hf, past, mask_kind, seq in (
                (False, 0, "bool", 3),
                (False, 2, "bool", 3),
                (True, 2, "additive", 3),
                (False, 2, "bool", 1),
                (True, 2, "additive", 1),
                (False, 0, "bool", 1),
            ):
                with self.subTest(
                    dtype=dtype, heads_first=hf, past=past, mask=mask_kind, seq=seq
                ):
                    batch, heads, kh, dim, vd = 2, 4, 2, 8, 6
                    q = rng.normal(size=(batch, heads, seq, dim)).astype(dtype)
                    k = rng.normal(size=(batch, kh, seq, dim)).astype(dtype)
                    v = rng.normal(size=(batch, kh, seq, vd)).astype(dtype)
                    pk = rng.normal(size=(batch, kh, past, dim)).astype(dtype)
                    pv = rng.normal(size=(batch, kh, past, vd)).astype(dtype)
                    mask = np.ones((batch, 1, seq, seq + past), dtype=np.bool_)
                    if seq > 1:
                        mask[:, :, 0] = False
                    mask[:, :, :, -1] = False
                    if mask_kind == "additive":
                        mask = np.where(mask, 0, -np.inf).astype(dtype)

                    def layout(x):
                        return x if hf else x.transpose(0, 2, 1, 3).reshape(batch, seq, -1)

                    y, present_k, present_v = self.run_op(
                        "Attention",
                        {
                            "q": layout(q),
                            "k": layout(k),
                            "v": layout(v),
                            "mask": mask,
                            "pk": pk,
                            "pv": pv,
                        },
                        outputs=("y", "present_k", "present_v"),
                        q_num_heads=heads,
                        kv_num_heads=kh,
                        is_causal=1,
                    )
                    expected_k, expected_v = (
                        np.concatenate((pk, k), 2),
                        np.concatenate((pv, v), 2),
                    )
                    np.testing.assert_array_equal(present_k, expected_k)
                    np.testing.assert_array_equal(present_v, expected_v)
                    keys = np.repeat(expected_k.astype(np.float32), heads // kh, axis=1)
                    values = np.repeat(expected_v.astype(np.float32), heads // kh, axis=1)
                    scores = q.astype(np.float32) @ keys.swapaxes(-1, -2) / np.sqrt(dim)
                    allowed = np.arange(seq + past)[None, :] <= np.arange(seq)[:, None] + past
                    if mask_kind == "bool":
                        scores = np.where(mask & allowed, scores, -np.inf)
                    else:
                        scores = np.where(allowed, scores + mask.astype(np.float32), -np.inf)
                    maximum = np.max(scores, axis=-1, keepdims=True)
                    scores = np.exp(scores - np.where(np.isfinite(maximum), maximum, 0))
                    denominator = scores.sum(axis=-1, keepdims=True)
                    probs = scores / np.where(denominator == 0, 1, denominator)
                    expected = probs @ values
                    self.close(y, layout(expected), dtype)

    def test_warp_attention_for_many_narrow_rows(self):
        rng = np.random.default_rng(7)
        batch, heads, kh, seq, past = 2, 4, 2, 40, 5
        for dtype in DTYPES:
            for width, hf, mask_kind in (
                (8, True, "bool"),
                (16, False, "additive"),
                (32, True, "additive"),
            ):
                with self.subTest(dtype=dtype, width=width, heads_first=hf, mask=mask_kind):
                    q, k, v = (
                        rng.normal(size=(batch, n, seq, width)).astype(dtype)
                        for n in (heads, kh, kh)
                    )
                    pk, pv = (
                        rng.normal(size=(batch, kh, past, width)).astype(dtype) for _ in "kv"
                    )
                    mask = rng.random((batch, 1, seq, seq + past)) < 0.8
                    # The first query row sees no key once combined with causality.
                    mask[:, :, 0] = False
                    if mask_kind == "additive":
                        mask = np.where(mask, 0, -np.inf).astype(dtype)

                    def layout(x):
                        return x if hf else x.transpose(0, 2, 1, 3).reshape(batch, seq, -1)

                    (y,) = self.run_op(
                        "Attention",
                        {
                            "q": layout(q),
                            "k": layout(k),
                            "v": layout(v),
                            "mask": mask,
                            "pk": pk,
                            "pv": pv,
                        },
                        q_num_heads=heads,
                        kv_num_heads=kh,
                        is_causal=1,
                    )
                    keys = np.repeat(np.concatenate((pk, k), 2).astype(np.float32), 2, axis=1)
                    values = np.repeat(np.concatenate((pv, v), 2).astype(np.float32), 2, axis=1)
                    scores = q.astype(np.float32) @ keys.swapaxes(-1, -2) / np.sqrt(width)
                    allowed = np.arange(seq + past)[None, :] <= np.arange(seq)[:, None] + past
                    if mask_kind == "bool":
                        scores = np.where(mask & allowed, scores, -np.inf)
                    else:
                        scores = np.where(allowed, scores + mask.astype(np.float32), -np.inf)
                    maximum = np.max(scores, axis=-1, keepdims=True)
                    scores = np.exp(scores - np.where(np.isfinite(maximum), maximum, 0))
                    denominator = scores.sum(axis=-1, keepdims=True)
                    expected = scores / np.where(denominator == 0, 1, denominator) @ values
                    self.assertTrue(np.all(expected[:, :, 0] == 0))
                    self.close(y, layout(expected), dtype)

    def test_split_fp16_decode_with_gqa_and_masked_splits(self):
        rng = np.random.default_rng(42)
        heads, kv_heads, past, width = 4, 2, 1025, 128
        q = rng.normal(size=(2, heads, 1, width)).astype(np.float16)
        k = rng.normal(size=(2, kv_heads, 1, width)).astype(np.float16)
        v = rng.normal(size=k.shape).astype(np.float16)
        pk = rng.normal(size=(2, kv_heads, past, width)).astype(np.float16)
        pv = rng.normal(size=pk.shape).astype(np.float16)
        allowed = rng.random((2, 1, 1, past + 1)) > 0.1
        allowed[0, ..., :128] = False
        allowed[1, ...] = False
        expected_k = np.concatenate((pk, k), axis=2)
        expected_v = np.concatenate((pv, v), axis=2)
        full_k = np.repeat(expected_k.astype(np.float32), 2, axis=1)
        full_v = np.repeat(expected_v.astype(np.float32), 2, axis=1)
        scores = q.astype(np.float32) @ full_k.swapaxes(-1, -2) / np.float32(np.sqrt(width))

        for heads_first, mask_kind in ((True, "bool"), (False, "additive"), (False, "batch")):
            with self.subTest(heads_first=heads_first, mask=mask_kind):

                def layout(x):
                    return x if heads_first else x.reshape(2, 1, -1)

                keep = (
                    np.array([True, False])[:, None, None, None]
                    if mask_kind == "batch"
                    else allowed
                )
                mask = (
                    np.where(keep, 0, -np.inf).astype(np.float16)
                    if mask_kind == "additive"
                    else keep
                )
                masked_scores = np.where(keep, scores, -np.inf)
                maximum = masked_scores.max(axis=-1, keepdims=True)
                weights = np.exp(masked_scores - np.where(np.isfinite(maximum), maximum, 0))
                denom = weights.sum(axis=-1, keepdims=True)
                expected = (weights / np.where(denom == 0, 1, denom)) @ full_v
                y, present_k, present_v = self.run_op(
                    "Attention",
                    {
                        "q": layout(q),
                        "k": layout(k),
                        "v": layout(v),
                        "mask": mask,
                        "pk": pk,
                        "pv": pv,
                    },
                    outputs=("y", "present_k", "present_v"),
                    q_num_heads=heads,
                    kv_num_heads=kv_heads,
                    is_causal=1,
                )
                self.close(y, layout(expected), np.float16)
                np.testing.assert_array_equal(y[1], 0)
                np.testing.assert_array_equal(present_k, expected_k)
                np.testing.assert_array_equal(present_v, expected_v)

    def test_tiled_prefill_gqa_keeps_per_head_masks(self):
        batch, heads, kv_heads, seq, past, width = 2, 4, 2, 513, 17, 128
        total = past + seq
        q = np.zeros((batch, heads, seq, width), dtype=np.float16)
        k = np.zeros((batch, kv_heads, total, width), dtype=np.float16)
        v = (
            (np.arange(batch * kv_heads * total * width) % 127)
            .reshape(k.shape)
            .astype(np.float16)
        )
        selected = ((2, total - 1, None, 21), (total - 2, None, 36, 11))
        mask = np.zeros((batch, heads, 1, total), dtype=np.bool_)
        expected = np.zeros_like(q)
        for b, keys in enumerate(selected):
            for h, key in enumerate(keys):
                if key is not None:
                    mask[b, h, 0, key] = True
                    expected[b, h, max(0, key - past) :, :] = v[b, h // 2, key]

        for heads_first in (True, False):
            with self.subTest(heads_first=heads_first):

                def layout(x):
                    return x if heads_first else x.transpose(0, 2, 1, 3).reshape(batch, seq, -1)

                (actual,) = self.run_op(
                    "Attention",
                    {
                        "q": layout(q),
                        "k": layout(k[:, :, past:, :]),
                        "v": layout(v[:, :, past:, :]),
                        "mask": mask,
                        "pk": k[:, :, :past, :],
                        "pv": v[:, :, :past, :],
                    },
                    q_num_heads=heads,
                    kv_num_heads=kv_heads,
                    is_causal=1,
                )
                np.testing.assert_array_equal(actual, layout(expected))

    def test_tiled_fp16_attention_across_query_and_key_tiles(self):
        rng = np.random.default_rng(42)
        heads, kv_heads, seq, past, width = 4, 2, 19, 53, 128
        q = rng.normal(size=(1, heads, seq, width)).astype(np.float16)
        k = rng.normal(size=(1, kv_heads, seq, width)).astype(np.float16)
        v = rng.normal(size=k.shape).astype(np.float16)
        pk = rng.normal(size=(1, kv_heads, past, width)).astype(np.float16)
        pv = rng.normal(size=pk.shape).astype(np.float16)
        allowed = rng.random((1, 1, seq, past + seq)) > 0.1
        allowed[..., 0, :] = False
        allowed[..., -1, :64] = False
        causal = np.arange(past + seq) <= past + np.arange(seq)[:, None]

        full_k = np.repeat(np.concatenate((pk, k), axis=2).astype(np.float32), 2, axis=1)
        full_v = np.repeat(np.concatenate((pv, v), axis=2).astype(np.float32), 2, axis=1)
        scores = q.astype(np.float32) @ full_k.swapaxes(-1, -2) / np.float32(np.sqrt(width))
        scores = np.where(allowed & causal, scores, -np.inf)
        maximum = scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores - np.where(np.isfinite(maximum), maximum, 0))
        denom = weights.sum(axis=-1, keepdims=True)
        expected = (weights / np.where(denom == 0, 1, denom)) @ full_v

        for heads_first in (True, False):
            with self.subTest(heads_first=heads_first):

                def layout(x):
                    if heads_first:
                        return x
                    return x.transpose(0, 2, 1, 3).reshape(1, seq, -1)

                mask = (
                    allowed if heads_first else np.where(allowed, 0, -np.inf).astype(np.float16)
                )
                (y,) = self.run_op(
                    "Attention",
                    {
                        "q": layout(q),
                        "k": layout(k),
                        "v": layout(v),
                        "mask": mask,
                        "pk": pk,
                        "pv": pv,
                    },
                    q_num_heads=heads,
                    kv_num_heads=kv_heads,
                    is_causal=1,
                )
                self.close(y, layout(expected), np.float16)
                np.testing.assert_array_equal(y[:, :, 0] if heads_first else y[:, 0], 0)

    def test_long_attention_prefill_uses_no_score_matrix(self):
        seq, heads, kv_heads, width = 1024, 4, 2, 8
        arena = olc.CudaArena()
        q = np.zeros((1, heads, seq, width), dtype=np.float32)
        k = np.zeros((1, kv_heads, seq, width), dtype=np.float32)
        v = np.broadcast_to(
            np.linspace(0, 1, seq, dtype=np.float32)[None, None, :, None], k.shape
        )
        (y,) = self.run_op("Attention", {"q": q, "k": k, "v": v}, is_causal=1, arena=arena)
        expected = np.broadcast_to(v[:, :1] / 2, q.shape)
        self.close(y, expected, np.float32)
        score_matrix_bytes = heads * seq * seq * np.dtype(np.float32).itemsize
        self.assertLess(arena.peak_allocated_size, score_matrix_bytes)

    def test_tiled_fp16_attention_uses_no_score_matrix_above_8192_keys(self):
        seq, past, width = 16, 8193, 128
        arena = olc.CudaArena()
        q = np.zeros((1, 2, seq, width), dtype=np.float16)
        k = np.zeros((1, 1, seq, width), dtype=np.float16)
        pk = np.zeros((1, 1, past, width), dtype=np.float16)
        pv = np.ones_like(pk)
        mask = np.ones((1, 1, 1, past + seq), dtype=np.bool_)
        feeds = {"q": q, "k": k, "v": k, "mask": mask, "pk": pk, "pv": pv}

        (y,) = self.run_op("Attention", feeds, is_causal=1, arena=arena)

        expected = past / (past + np.arange(1, seq + 1, dtype=np.float32))
        self.close(y, np.broadcast_to(expected[None, None, :, None], y.shape), np.float16)
        tensor_bytes = (
            sum(x.nbytes for x in feeds.values()) + y.nbytes + 2 * (pk.nbytes + k.nbytes)
        )
        self.assertLessEqual(arena.peak_allocated_size, tensor_bytes)

    def test_staged_attention_preserves_workspace_until_last_kernel(self):
        width, keys = 8, 8193
        q = np.zeros((1, 1, 1, width), dtype=np.float32)
        k = np.zeros((1, 1, keys, width), dtype=np.float32)
        v = np.linspace(0, 1, k.size, dtype=np.float32).reshape(k.shape)
        for arena in (None, olc.CudaArena()):
            with self.subTest(custom_arena=arena is not None):
                (y,) = self.run_op("Attention", {"q": q, "k": k, "v": v}, arena=arena)
                self.close(y, v.mean(axis=2, keepdims=True), np.float32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
