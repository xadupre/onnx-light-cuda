"""
Abs on a GPU
============

Runs a model with a single ``Abs`` node with the CUDA kernel.
Execution is skipped when no CUDA device is visible.
"""

import numpy as np
from onnx_light.onnx_lib import parser
from onnx_light.onnx_py._onnxpykernels import runtime

import onnx_light_cuda as olc

for kernel in olc.registered_kernels():
    print(kernel)

# %%
# The model.

model = parser.parse_model(
    '<ir_version: 10, opset_import: ["" : 18]>agraph (float[N] x) => (float[N] y) { y = Abs(x) }'
)

# %%
# Execution on the first GPU: the input is copied to the device, the output
# is copied back to the host.

if olc.device_count() == 0:
    print("no CUDA device, execution skipped")
else:
    x = np.array([-1.5, 2.0, -3.25, 0.0], dtype=np.float32)
    context = olc.make_runtime_context(device_index=0)
    olc.set_kernel_usage_recording(context, True)
    context.put("x", olc.to_device(context, x, "x"), "input")
    runtime.RuntimeSession(model).run(context)
    y = olc.to_host(context.get("y"))
    print("input :", x)
    print("output:", y)
    print("used kernels:", olc.used_kernel_names(context))
    np.testing.assert_array_equal(y, np.abs(x))
