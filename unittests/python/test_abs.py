# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests of the CUDA ``Abs`` kernel (skipped without a GPU)."""

import unittest

import ml_dtypes
import numpy as np
from onnx_light.ext_test_case import ExtTestCase
from onnx_light.onnx_lib import parser
from onnx_light.onnx_py._onnxpykernels import runtime

import onnx_light_cuda as olc

try:
    import torch
except ImportError:
    torch = None

_ONNX_TYPES = {
    np.float32: "float",
    np.float64: "double",
    np.float16: "float16",
    ml_dtypes.bfloat16: "bfloat16",
    np.int8: "int8",
    np.int16: "int16",
    np.int32: "int32",
    np.int64: "int64",
}


def _abs_model(dtype):
    onnx_type = _ONNX_TYPES[dtype]
    return parser.parse_model(
        '<ir_version: 10, opset_import: ["" : 18]>'
        f"agraph ({onnx_type}[N] x) => ({onnx_type}[N] y) {{ t = Abs(x) y = Abs(t) }}"
    )


@unittest.skipIf(olc.device_count() == 0, "No CUDA device available.")
class TestAbs(ExtTestCase):
    def _run(self, context, model, x):
        session = runtime.RuntimeSession(model)
        context.put("x", olc.to_device(context, x, "x"), "input")
        session.run(context)
        y = context.get("y")
        self.assertEqual(y.device, "GPU0")
        return olc.to_host(y)

    def test_all_types(self):
        for dtype in _ONNX_TYPES:
            with self.subTest(dtype=dtype):
                x = np.array([-3, -1, 0, 2, 5], dtype=dtype)
                context = olc.make_runtime_context()
                self.assertEqualArray(np.abs(x), self._run(context, _abs_model(dtype), x))

    def test_signed_minimum_wraps(self):
        x = np.array([np.iinfo(np.int8).min, -1], dtype=np.int8)
        context = olc.make_runtime_context()
        self.assertEqualArray(np.abs(x), self._run(context, _abs_model(np.int8), x))

    def test_large_input_and_arena_reuse(self):
        x = np.linspace(-4.0, 4.0, 1 << 20, dtype=np.float32)
        arena = olc.CudaArena(retention_cap=4 * x.nbytes)
        context = olc.make_runtime_context(arena=arena)
        model = _abs_model(np.float32)
        for _ in range(3):
            self.assertEqualArray(np.abs(x), self._run(context, model, x))
        allocated = arena.block_allocation_count
        self.assertEqualArray(np.abs(x), self._run(context, model, x))
        self.assertEqual(arena.block_allocation_count, allocated)

    def test_kernel_usage(self):
        context = olc.make_runtime_context()
        olc.set_kernel_usage_recording(context, True)
        self._run(context, _abs_model(np.float32), np.array([-1.0], dtype=np.float32))
        self.assertEqual(olc.used_kernel_names(context), ["onnx_light_cuda::Abs"] * 2)
        olc.clear_used_kernel_names(context)
        self.assertEqual(olc.used_kernel_names(context), [])

    def test_global_registration(self):
        olc.register_kernels()
        context = olc.make_runtime_context(register=False)
        olc.set_kernel_usage_recording(context, True)
        x = np.array([-2.0, 3.0], dtype=np.float32)
        self.assertEqualArray(np.abs(x), self._run(context, _abs_model(np.float32), x))
        self.assertEqual(olc.used_kernel_names(context), ["onnx_light_cuda::Abs"] * 2)

    def test_to_host_round_trip_keeps_shape(self):
        context = olc.make_runtime_context()
        x = np.arange(-6, 6, dtype=np.int64).reshape((3, 4))
        self.assertEqualArray(x, olc.to_host(olc.to_device(context, x)))

    def test_device_output_feeds_another_context(self):
        x = np.array([-2.0, 0.5, -1.0], dtype=np.float32)
        first = olc.make_runtime_context()
        first.put("x", olc.to_device(first, x, "x"), "input")
        runtime.RuntimeSession(_abs_model(np.float32)).run(first)
        second = olc.make_runtime_context()
        second.put("x", first.get("y"), "input")
        runtime.RuntimeSession(_abs_model(np.float32)).run(second)
        self.assertEqual(second.get("y").device, "GPU0")
        self.assertEqualArray(np.abs(x), olc.to_host(second.get("y")))


@unittest.skipIf(torch is None or not torch.cuda.is_available(), "PyTorch with CUDA missing.")
@unittest.skipIf(olc.device_count() == 0, "No CUDA device available.")
class TestAbsTorch(ExtTestCase):
    def test_torch_tensors_in_and_out_without_copy(self):
        x = torch.tensor([-1.5, 2.0, -3.25, 0.0], device="cuda:0")
        context = olc.make_runtime_context()
        context.put("x", runtime.Tensor.from_dlpack(x, "x"), "input")
        runtime.RuntimeSession(_abs_model(np.float32)).run(context)
        self.assertEqual(context.get("x").device, "GPU0")
        y = torch.from_dlpack(context.get("y"))
        self.assertEqual(y.device, x.device)
        self.assertEqual(torch.from_dlpack(context.get("x")).data_ptr(), x.data_ptr())
        torch.testing.assert_close(y, x.abs())


if __name__ == "__main__":
    unittest.main(verbosity=2)
