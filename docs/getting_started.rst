Getting started
===============

Requirements
------------

* a CUDA toolkit (``nvcc``), 12.x or 13.x,
* `onnx-light 0.2.14 <https://github.com/xadupre/onnx-light/releases/tag/0.2.14>`_, installed or built
  from source,
* CMake 3.24 or newer and a C++17 compiler.

A GPU is only required to execute the kernels: everything builds without one
and the tests that need a device skip themselves.

Build in place
--------------

.. code-block:: bash

    CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=native" \
        python setup.py build_ext --inplace --cpp-tests --onnx-light-source
    PYTHONPATH=$PWD:$PYTHONPATH python -m pytest unittests

``--cpp-tests`` builds and runs the C++ unit tests,
``--onnx-light-source`` links against the onnx-light runtime already
importable from Python.

With pixi
---------

.. code-block:: bash

    pixi run build
    pixi run test

Run a model
-----------

.. code-block:: python

    import numpy as np
    import onnx_light_cuda as olc
    from onnx_light.onnx_lib import parser
    from onnx_light.onnx_py._onnxpykernels import runtime

    model = parser.parse_model(
        '<ir_version: 10, opset_import: ["" : 18]>'
        "agraph (float[N] x) => (float[N] y) { y = Abs(x) }"
    )
    context = olc.make_runtime_context(device_index=0)
    x = np.array([-1, 2, -3], dtype=np.float32)
    context.put("x", olc.to_device(context, x, "x"), "input")
    runtime.RuntimeSession(model).run(context)
    print(olc.to_host(context.get("y")))  # [1. 2. 3.]

C++ only
--------

``ml_cuda_compute`` is a standalone static library exposing the CUDA kernels
without any dependency on onnx-light:

.. code-block:: cmake

    find_package(onnx_light_cuda CONFIG REQUIRED)
    target_link_libraries(app PRIVATE onnx_light_cuda::ml_cuda_compute)

Technical details
-----------------

CUDA graph optimization
~~~~~~~~~~~~~~~~~~~~~~~

``onnx_light_cuda.optimize_model_for_cuda(model)`` optimizes an in-memory
copy of the ONNX model without modifying the original.

Low-precision ``MatMul`` followed by bias ``Add`` stays as two operations.
The ONNX graph rounds the ``MatMul`` result before adding the bias; the
standard cuBLASLt bias epilogue adds the bias before that rounding. For
example, an FP16 projection with a FLOAT accumulator of ``1 + 2^-11``
and bias ``-1`` produces ``0`` with the separate operations but ``2^-11``
with the fused epilogue.

On the `Qwen2 layer-0 Q/K/V benchmark <https://github.com/xadupre/onnx-light-cuda/issues/24>`_,
the epilogue changed 18 to 23% of FP16 projection values at 4,096 tokens
and did not improve single-token decode.
