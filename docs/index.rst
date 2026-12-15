onnx-light-cuda
===============

**onnx-light-cuda** provides CUDA kernels for
`onnx-light <https://github.com/xadupre/onnx-light>`_, including Qwen3 transformer
operators in FLOAT16, FLOAT32 and BFLOAT16. Kernels run on a ``RuntimeContext``
targeting a GPU: data inputs, intermediates and outputs stay in device memory.
Shape/axes control tensors may remain on the host.

.. toctree::
    :maxdepth: 2

    getting_started
    technical_details
    auto_examples/index
    api/index
    changelog
