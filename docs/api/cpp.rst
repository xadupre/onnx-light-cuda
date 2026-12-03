C++ API
=======

onnx_light_cuda
---------------

Kernels and registration helpers built on top of onnx-light.

.. doxygenclass:: onnx_light_cuda::AbsKernel
    :members:

.. doxygenclass:: onnx_light_cuda::CudaArena
    :members:

.. doxygenfile:: register_kernels.h

.. doxygenfile:: cuda_arena.h
    :sections: func

ml_cuda_compute
---------------

Standalone CUDA library, independent from onnx-light.

.. doxygennamespace:: ml_cuda_compute
    :members:
