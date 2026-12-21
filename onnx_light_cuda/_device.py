# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""CUDA device helpers: arena, runtime context and host/device transfers.

onnx-light never allocates GPU memory by itself: a ``RuntimeContext``
targeting ``GPU<i>`` allocates every device tensor from its ``DeviceArena``.
:class:`CudaArena` uses CUDA's memory allocator directly, so no other
framework (such as PyTorch) is required.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from onnx_light.onnx.helper import np_dtype_to_tensor_dtype, tensor_dtype_to_np_dtype
from onnx_light.onnx_py._onnxpykernels import runtime

from ._register import _extension


def device_count() -> int:
    """Returns the number of visible CUDA devices, ``0`` when none is available."""
    return int(_extension().device_count())


def compiled_architectures() -> list[str]:
    """Returns the CUDA architectures the kernels were compiled for.

    Names follow nvcc: ``sm_XX`` is machine code for compute capability
    ``X.X``, ``compute_XX`` is PTX the driver compiles for newer GPUs,
    e.g. ``["sm_89", "sm_90", "sm_100", "sm_110", "sm_120", "compute_120"]``.
    It does not need a GPU.
    """
    return list(_extension().compiled_architectures())


def synchronize(device_index: int = 0) -> None:
    """Waits for all work queued on ``device_index`` and reports kernel failures.

    Kernels running on a context created with the default native arena record
    invalid data, such as an out-of-bounds ``Gather`` index or an integer
    division by zero, without blocking the host. The error is raised as
    :class:`ValueError` here or by :func:`to_host`, then cleared.
    """
    _extension().synchronize(device_index)


class CudaArena(runtime.DeviceArena):
    """``DeviceArena`` backed by CUDA's legacy-default-stream memory pool.

    Released blocks go back to CUDA by default, so a small tensor cannot pin a
    much larger arena block. ``reserved_size`` excludes memory cached by CUDA's
    pool. With a compatible onnx-light, ``held_size`` includes it through
    :meth:`backend_cached_size`.
    Devices without pool support use synchronous CUDA allocation and free.

    :param device_index: CUDA device index, the arena manages ``GPU<index>``
    :param retention_cap: nonzero to opt into the base arena's best-fit reuse
    """

    def __init__(self, device_index: int = 0, retention_cap: int = 0):
        super().__init__(f"GPU{device_index}")
        self.retention_cap = retention_cap
        self.device_index = device_index

    def allocate_block(self, nbytes: int) -> Any:
        return _extension().allocate_buffer(nbytes, self.device_index)

    def copy_block(self, destination: Any, source: Any, nbytes: int) -> None:
        _extension().copy_buffer(destination, source, nbytes)

    def backend_cached_size(self) -> int:
        """Returns the bytes CUDA's pool keeps cached on the arena's device."""
        return int(_extension().pool_cached_size(self.device_index))


def _arena_statistics(context: Any) -> dict[str, int]:
    """Returns ``total_allocated_size``, ``peak_allocated_size``, ``reserved_size``
    and, when supported by onnx-light, ``held_size`` of ``context``'s arena,
    including a native arena not visible from Python."""
    return dict(_extension().arena_statistics(context))


def make_runtime_context(
    device_index: int = 0,
    opset: int = 18,
    arena: Any = None,
    register: bool = True,
    allow_host_tensors: bool = False,
    *,
    retention_cap: int = 0,
) -> Any:
    """Creates a ``RuntimeContext`` running on ``GPU<device_index>``.

    :param device_index: CUDA device index
    :param opset: default ONNX opset of the kernel context
    :param arena: device arena; when ``None``, the context owns a native C++
        CUDA arena that allocates without Python callbacks
    :param register: registers every onnx-light-cuda kernel on the context
    :param allow_host_tensors: accepts CPU control tensors (shapes/axes); data kernels
        still require GPU tensors
    :param retention_cap: maximum bytes kept in the native arena's free list;
        defaults to zero. Set the retention policy on ``arena`` itself when supplying one.
    :return: the runtime context
    """
    if arena is None:
        return _extension().make_native_runtime_context(
            device_index, opset, allow_host_tensors, register, retention_cap
        )
    if retention_cap != 0:
        raise ValueError("Set the retention policy on the supplied arena, not on the context.")
    context = runtime.RuntimeContext(
        runtime.KernelContext(runtime.default_opset(opset)),
        device=f"GPU{device_index}",
        device_arena=arena,
        allow_host_tensors=allow_host_tensors,
    )
    if register:
        _extension().register_all_kernels_for_session(context, True)
    return context


def to_device(context: Any, array: Any, name: str = "") -> Any:
    """Copies a NumPy array into a tensor allocated from ``context``'s arena.

    :param context: ``RuntimeContext`` targeting a GPU with a device arena
    :param array: NumPy array (``ml_dtypes.bfloat16`` is supported)
    :param name: tensor name
    :return: onnx-light ``Tensor`` resident on the context's GPU
    """
    array = np.asarray(array)
    data_type = np_dtype_to_tensor_dtype(array.dtype)
    return _extension().to_device(
        context,
        np.ascontiguousarray(array).reshape(-1).view(np.uint8),
        data_type,
        list(array.shape),
        name,
    )


def to_host(tensor: Any) -> np.ndarray:
    """Copies a GPU-resident onnx-light ``Tensor`` into a new NumPy array.

    The copy waits for every kernel queued on the default stream. It raises
    :class:`ValueError` for invalid data recorded by kernels of any native-arena
    context on the tensor's GPU (see :func:`synchronize`).
    """
    dtype = np.dtype(tensor_dtype_to_np_dtype(tensor.data_type))
    shape = tuple(tensor.shape)
    output = np.empty(int(np.prod(shape, dtype=np.int64)) * dtype.itemsize, dtype=np.uint8)
    _extension().to_host(tensor, output)
    return output.view(dtype).reshape(shape)
