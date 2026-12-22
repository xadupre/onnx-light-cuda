# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Device helper tests, with GPU allocation tests skipped when CUDA is unavailable."""

import unittest

import numpy as np
from onnx_light.ext_test_case import ExtTestCase
from onnx_light.onnx_py._onnxpykernels import runtime

import onnx_light_cuda as olc
from onnx_light_cuda._device import _arena_statistics
from onnx_light_cuda._register import _extension


class TestDeviceHelpers(ExtTestCase):
    def test_device_count(self):
        self.assertGreaterEqual(olc.device_count(), 0)

    def test_compiled_architectures(self):
        architectures = olc.compiled_architectures()
        self.assertTrue(architectures)
        for name in architectures:
            self.assertRegex(name, r"^(sm|compute)_[0-9]+[a-z]?$")

    def test_arena_device(self):
        self.assertEqual(olc.CudaArena(1).device, "GPU1")
        self.assertEqual(olc.CudaArena().total_allocated_size, 0)

    def test_arena_statistics_held_size_availability(self):
        for arena in (olc.CudaArena(), None):
            context = olc.make_runtime_context(arena=arena, register=False)
            self.assertEqual(
                "held_size" in _arena_statistics(context),
                hasattr(runtime.DeviceArena, "held_size"),
            )

    def test_make_runtime_context_registers_kernels(self):
        context = olc.make_runtime_context(register=False)
        self.assertEqual(olc.register_kernels_for_session(context), len(olc.registered_kernels()))
        self.assertFalse(olc.register_kernel_for_session(context, "", "Abs", replace=False))
        self.assertTrue(olc.register_kernel_for_session(context, "ai.onnx", "Abs"))

    def test_default_arena_does_not_pin_a_large_block_with_a_small_tensor(self):
        if olc.device_count() == 0:
            self.skipTest("No CUDA device available")
        large = np.zeros(1 << 20, dtype=np.float32)
        values = np.array([7, -3], dtype=np.float32)
        for arena in (olc.CudaArena(), None):
            with self.subTest(native=arena is None):
                context = olc.make_runtime_context(arena=arena, register=False)
                temporary = olc.to_device(context, large)
                del temporary

                small = olc.to_device(context, values)
                self.assertEqual(_arena_statistics(context)["reserved_size"], values.nbytes)
                temporary = olc.to_device(context, large)
                self.assertEqual(
                    _arena_statistics(context)["reserved_size"], values.nbytes + large.nbytes
                )
                self.assertEqualArray(values, olc.to_host(small))
                del temporary

    def test_held_size_includes_the_memory_cached_by_the_pool(self):
        if not hasattr(runtime.DeviceArena, "held_size"):
            self.skipTest("onnx-light does not support held_size")
        if olc.device_count() == 0:
            self.skipTest("No CUDA device available")
        large = np.zeros(1 << 20, dtype=np.float32)
        for arena in (olc.CudaArena(), None):
            with self.subTest(native=arena is None):
                context = olc.make_runtime_context(arena=arena, register=False)
                temporary = olc.to_device(context, large)
                del temporary
                # The arena gave the block back to CUDA; its pool may keep it.
                statistics = _arena_statistics(context)
                self.assertEqual(statistics["reserved_size"], 0)
                self.assertEqual(statistics["held_size"], _extension().pool_cached_size(0))
                if arena is not None:
                    self.assertEqual(arena.held_size, statistics["held_size"])

    def test_to_device_requires_gpu_context(self):
        context = runtime.RuntimeContext(runtime.KernelContext(runtime.default_opset(18)))
        with self.assertRaises(ValueError):
            olc.to_device(context, np.array([-1.0], dtype=np.float32))

    def test_native_arena_retains_small_blocks_for_reuse(self):
        if olc.device_count() == 0:
            self.skipTest("No CUDA device available")
        values = np.array([7, -3], dtype=np.float32)
        context = olc.make_runtime_context(register=False, retention_cap=values.nbytes)
        temporary = olc.to_device(context, np.zeros(2 * values.size, dtype=values.dtype))
        del temporary
        self.assertEqual(_arena_statistics(context)["reserved_size"], 0)

        temporary = olc.to_device(context, values)
        del temporary
        self.assertEqual(_arena_statistics(context)["reserved_size"], values.nbytes)
        small = olc.to_device(context, values[::-1])
        self.assertEqual(_arena_statistics(context)["reserved_size"], values.nbytes)
        self.assertEqualArray(values[::-1], olc.to_host(small))

    def test_to_host_requires_device_tensor(self):
        x = np.array([-1.0], dtype=np.float32)
        tensor = runtime.tensor_from_numpy("x", 1, [1], x.view(np.uint8), copy=True)
        with self.assertRaises(ValueError):
            olc.to_host(tensor)


if __name__ == "__main__":
    unittest.main(verbosity=2)
