"""
PyTorch CUDA tensors as inputs and outputs
==========================================

The model consumes a PyTorch CUDA tensor and its output is exposed back to
PyTorch, both through DLPack and without any copy: the data never leaves the
GPU. Execution is skipped when PyTorch or a CUDA device is missing.
"""

from onnx_light.onnx_lib import parser
from onnx_light.onnx_py._onnxpykernels import runtime

import onnx_light_cuda as olc

try:
    import torch
except ImportError:
    torch = None

HAS_CUDA = torch is not None and torch.cuda.is_available() and olc.device_count() > 0
print("PyTorch with CUDA available:", HAS_CUDA)

model = parser.parse_model(
    '<ir_version: 10, opset_import: ["" : 18]>agraph (float[N] x) => (float[N] y) { y = Abs(x) }'
)

# %%
# Input
# -----
#
# ``Tensor.from_dlpack`` wraps the PyTorch buffer: the onnx-light tensor keeps
# the PyTorch tensor alive and points to the same device memory.

if HAS_CUDA:
    x = torch.tensor([-1.5, 2.0, -3.25, 0.0], device="cuda:0")
    x_ol = runtime.Tensor.from_dlpack(x, "x")
    print("input on", x_ol.device, "shape", x_ol.shape)

    context = olc.make_runtime_context(device_index=0)
    context.put("x", x_ol, "input")
    runtime.RuntimeSession(model).run(context)

# %%
# Output
# ------
#
# ``torch.from_dlpack`` exposes the output allocated by the context's arena.
# Both libraries use the legacy default CUDA stream, so PyTorch can consume
# the result without explicit synchronization. The buffer belongs to the
# context: clone it before running the context again to keep the result.

if HAS_CUDA:
    y = torch.from_dlpack(context.get("y"))
    print("output:", y, "on", y.device)
    torch.testing.assert_close(y, x.abs())
    y = y.clone()
