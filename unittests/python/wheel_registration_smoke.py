# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise an installed release wheel; runs the kernel only when a GPU is visible."""

import importlib.machinery
from importlib.metadata import version
from importlib.util import find_spec

import numpy as np
from onnx_light.onnx_lib import parser
from onnx_light.onnx_py._onnxpykernels import runtime

import onnx_light_cuda as olc

assert version("onnx-light-cuda") == olc.__version__

extension = find_spec("onnx_light_cuda.onnx_py._cudaregister")
assert extension is not None and extension.origin is not None
assert any(extension.origin.endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES)
assert olc.registered_kernel_names()["Abs"] == "onnx_light_cuda::Abs"

context = olc.make_runtime_context(register=False)
assert olc.register_kernels_for_session(context) == len(olc.registered_kernels())

if olc.device_count() > 0:
    model = parser.parse_model(
        '<ir_version: 10, opset_import: ["" : 18]>'
        "agraph (float[N] x) => (float[N] y) { y = Abs(x) }"
    )
    olc.set_kernel_usage_recording(context, True)
    context.put("x", olc.to_device(context, np.array([-1.0, 2.0], dtype=np.float32)), "input")
    runtime.RuntimeSession(model).run(context)
    np.testing.assert_array_equal(olc.to_host(context.get("y")), [1.0, 2.0])
    assert olc.used_kernel_names(context) == ["onnx_light_cuda::Abs"]
print("onnx-light-cuda wheel OK, CUDA devices:", olc.device_count())
