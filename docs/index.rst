onnx-light-cuda
===============

**onnx-light-cuda** provides CUDA kernels for
`onnx-light <https://github.com/xadupre/onnx-light>`_. It only ships the
``Abs`` kernel for now. Kernels run on a ``RuntimeContext`` targeting a GPU:
inputs, intermediates and outputs stay in device memory.

.. toctree::
    :maxdepth: 2

    getting_started
    auto_examples/index
    api/index
    changelog
