"""
onnx-light CUDA tensors as inputs and outputs
=============================================

Inputs and outputs are onnx-light ``Tensor`` objects resident on the GPU.
The output of a first model feeds a second model without any round trip to
the host; only the final result is copied back for display. Execution is
skipped when no CUDA device is visible.
"""

import numpy as np
from onnx_light.onnx_lib import parser
from onnx_light.onnx_py._onnxpykernels import runtime

import onnx_light_cuda as olc

HAS_CUDA = olc.device_count() > 0
print("CUDA device available:", HAS_CUDA)

model1 = parser.parse_model(
    '<ir_version: 10, opset_import: ["" : 18]>agraph (float[N] x) => (float[N] y) { y = Abs(x) }'
)
model2 = parser.parse_model(
    '<ir_version: 10, opset_import: ["" : 18]>agraph (float[N] y) => (float[N] z) { z = Abs(y) }'
)

# %%
# First model
# -----------
#
# The input is copied once into the arena of the first context.

if HAS_CUDA:
    x = np.linspace(-2.0, 2.0, 5, dtype=np.float32)
    context1 = olc.make_runtime_context(device_index=0)
    context1.put("x", olc.to_device(context1, x, "x"), "input")
    runtime.RuntimeSession(model1).run(context1)

# %%
# The output is an onnx-light tensor living on the GPU: host accessors such as
# ``raw_data`` raise.

if HAS_CUDA:
    y_gpu = context1.get("y")
    print("y on", y_gpu.device, "shape", y_gpu.shape)
    try:
        y_gpu.raw_data()
    except ValueError as e:
        print("raw_data:", e)

# %%
# Second model
# ------------
#
# The output of the first model feeds the second one, in another context,
# without leaving the GPU.

if HAS_CUDA:
    context2 = olc.make_runtime_context(device_index=0)
    context2.put("y", y_gpu, "input")
    runtime.RuntimeSession(model2).run(context2)
    z_gpu = context2.get("z")
    print("z on", z_gpu.device)

# %%
# Only the final result is copied to the host.

if HAS_CUDA:
    z = olc.to_host(z_gpu)
    print("input :", x)
    print("output:", z)
    np.testing.assert_array_equal(z, np.abs(x))
