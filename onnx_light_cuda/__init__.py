"""
onnx-light-cuda provides CUDA kernels for onnx-light.

The available operators and data types are exposed by
:func:`registered_kernels`, including transformer kernels for Qwen3. Kernels run on
a ``RuntimeContext`` targeting a GPU (see :func:`make_runtime_context`):
inputs, intermediates and outputs stay in device memory.
"""

from ._device import (
    CudaArena,
    compiled_architectures,
    device_count,
    make_runtime_context,
    synchronize,
    to_device,
    to_host,
)
from ._register import (
    RegisteredKernel,
    clear_used_kernel_names,
    register_kernel_for_session,
    register_kernel_global,
    register_kernels,
    register_kernels_for_session,
    register_kernels_global,
    registered_kernel_names,
    registered_kernels,
    set_kernel_usage_recording,
    used_kernel_names,
)
from ._optimize import optimize_model_for_cuda

__version__ = "0.2.16"

__all__ = [
    "CudaArena",
    "RegisteredKernel",
    "clear_used_kernel_names",
    "compiled_architectures",
    "device_count",
    "make_runtime_context",
    "optimize_model_for_cuda",
    "register_kernel_for_session",
    "register_kernel_global",
    "register_kernels",
    "register_kernels_for_session",
    "register_kernels_global",
    "registered_kernel_names",
    "registered_kernels",
    "set_kernel_usage_recording",
    "synchronize",
    "to_device",
    "to_host",
    "used_kernel_names",
]
