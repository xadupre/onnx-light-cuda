Python API
==========

.. automodule:: onnx_light_cuda

Device
------

.. autofunction:: onnx_light_cuda.device_count

.. autofunction:: onnx_light_cuda.compiled_architectures

.. autofunction:: onnx_light_cuda.synchronize

.. autofunction:: onnx_light_cuda.make_runtime_context

.. autofunction:: onnx_light_cuda.to_device

.. autofunction:: onnx_light_cuda.to_host

.. autoclass:: onnx_light_cuda.CudaArena
    :members:

Registration
------------

.. autoclass:: onnx_light_cuda.RegisteredKernel
    :members:

.. autofunction:: onnx_light_cuda.register_kernels

.. autofunction:: onnx_light_cuda.register_kernels_global

.. autofunction:: onnx_light_cuda.register_kernel_global

.. autofunction:: onnx_light_cuda.register_kernels_for_session

.. autofunction:: onnx_light_cuda.register_kernel_for_session

.. autofunction:: onnx_light_cuda.registered_kernel_names

.. autofunction:: onnx_light_cuda.registered_kernels

Usage recording
---------------

.. autofunction:: onnx_light_cuda.set_kernel_usage_recording

.. autofunction:: onnx_light_cuda.used_kernel_names

.. autofunction:: onnx_light_cuda.clear_used_kernel_names
