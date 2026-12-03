# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Register onnx-light-cuda kernels into onnx-light's C++ dispatch table.

``onnx-light`` evaluates every node against its C++ ``KernelDispatchTable``
keyed by ``(domain, op_type, device)``. ``onnx-light-cuda`` ships CUDA
``KernelBase`` subclasses and exposes bindings that install them for GPU
devices, either process-wide or on a single GPU ``RuntimeContext``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, NamedTuple


class RegisteredKernel(NamedTuple):
    """Immutable record describing one onnx-light-cuda kernel registration.

    It mirrors ``onnx_light_cuda::KernelRegistration``: the ONNX operator
    domain and ``op_type``, the device (``"GPU0"`` for the inventory), the
    library-qualified C++ kernel name recorded when it runs, the supported
    element types (``TensorProto::DataType`` names such as ``"FLOAT"``) and
    optional inclusive opset bounds.
    """

    domain: str
    op_type: str
    device: str
    kernel_name: str
    types: tuple[str, ...]
    since_version: int | None
    until_version: int | None


def _extension() -> Any:
    # Loads onnx-light's runtime first so the registration extension links to
    # the already loaded lib_onnx_core and shares its nanobind types.
    import_module("onnx_light.onnx_py._onnxpykernels")
    import_module("onnx_light.onnx_py._onnxpybackend")
    return import_module("onnx_light_cuda.onnx_py._cudaregister")


def _runtime_context(context: Any) -> Any:
    """Accepts a ``RuntimeContext`` or an object exposing one as ``_ctx``."""
    return getattr(context, "_ctx", context)


def register_kernels() -> None:
    """Registers every kernel process-wide for every visible CUDA device.

    Nodes resolved afterwards by a ``RuntimeContext`` targeting ``GPU<i>``
    use the CUDA kernels. Does nothing when no CUDA device is visible.
    """
    _extension().register_all_kernels()


def register_kernel_global(domain: str, op_type: str, *, replace: bool = True) -> bool:
    """Registers one kernel process-wide for every visible CUDA device.

    Returns ``True`` when at least one factory was installed. With
    ``replace=False`` existing registrations are kept. Unknown pairs raise
    :class:`ValueError`.
    """
    return bool(_extension().register_kernel_global(domain, op_type, replace))


def register_kernels_global(*, replace: bool = True) -> int:
    """Registers every kernel process-wide and returns the number installed."""
    return int(_extension().register_all_kernels_global(replace))


def register_kernel_for_session(
    context: Any, domain: str, op_type: str, *, replace: bool = True
) -> bool:
    """Registers one kernel only on ``context``, for its GPU device.

    ``context`` is a ``RuntimeContext`` created with a GPU ``device`` and a
    ``device_arena`` (see :func:`make_runtime_context`). Unknown pairs and
    host contexts raise :class:`ValueError`.
    """
    return bool(
        _extension().register_kernel_for_session(
            _runtime_context(context), domain, op_type, replace
        )
    )


def register_kernels_for_session(context: Any, *, replace: bool = True) -> int:
    """Registers every kernel only on ``context`` and returns the number installed."""
    return int(_extension().register_all_kernels_for_session(_runtime_context(context), replace))


def registered_kernels() -> tuple[RegisteredKernel, ...]:
    """Returns one record per kernel registration, sorted deterministically.

    The inventory is collected without installing anything and without a
    GPU; it reports ``GPU0`` as the device.
    """
    return tuple(
        RegisteredKernel(domain, op_type, device, kernel_name, tuple(types), since, until)
        for domain, op_type, device, kernel_name, types, since, until in (
            _extension().registered_kernels()
        )
    )


def registered_kernel_names() -> dict[str, str]:
    """Returns ``{op_type: kernel name}``, e.g. ``{"Abs": "onnx_light_cuda::Abs"}``."""
    return {record.op_type: record.kernel_name for record in registered_kernels()}


def used_kernel_names(context: Any) -> list[str]:
    """Returns the kernel names recorded by ``context`` since its last clear.

    Recording is disabled by default, see :func:`set_kernel_usage_recording`.
    """
    return list(_extension().used_kernel_names(_runtime_context(context)))


def clear_used_kernel_names(context: Any) -> None:
    """Clears ``context``'s kernel log without changing whether recording is enabled."""
    _extension().clear_used_kernel_names(_runtime_context(context))


def set_kernel_usage_recording(context: Any, enabled: bool) -> None:
    """Enables or disables kernel usage recording on ``context``."""
    _extension().set_kernel_usage_recording(_runtime_context(context), enabled)
