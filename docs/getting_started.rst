Getting Started
===============

Installation
------------

Requirements
~~~~~~~~~~~~

* a CUDA toolkit (``nvcc``), 12.x or 13.x,
* `onnx-light 0.3.0 <https://github.com/xadupre/onnx-light/releases/tag/0.3.0>`_, installed or built
  from source,
* CMake 3.24 or newer and a C++17 compiler.

A GPU is only required to execute the kernels: everything builds without one
and the tests that need a device skip themselves.

Build in place
~~~~~~~~~~~~~~

.. code-block:: bash

    python setup.py build_ext --inplace --cpp-tests --onnx-light-source
    PYTHONPATH=$PWD:$PYTHONPATH python -m pytest unittests

``--cpp-tests`` builds and runs the C++ unit tests,
``--onnx-light-source`` links against the onnx-light runtime already
importable from Python.

``setup.py`` builds only for the CUDA GPUs detected on this machine. Add
``--cuda-portable`` to build for Ada (``sm_89``) and every later major
architecture instead, which also works without a GPU.
:func:`onnx_light_cuda.compiled_architectures` returns the list used.

The fatbinary embedding every architecture is compressed
(``--compress-mode=size``); the driver decompresses only the image matching
the GPU. Set ``-DONNX_LIGHT_CUDA_FATBIN_COMPRESSION=none`` (or ``speed``,
``balance``, ``default``) to change it.

With pixi
~~~~~~~~~

.. code-block:: bash

    pixi run build
    pixi run test

Quick Start
-----------

Run a model
~~~~~~~~~~~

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
    context.put("x", olc.to_device(context, x), "input")
    runtime.RuntimeSession(model).run(context)
    print(olc.to_host(context.get("y")))  # [1. 2. 3.]

C++ only
~~~~~~~~

``ml_cuda_compute`` is a standalone static library exposing the CUDA kernels
without any dependency on onnx-light:

.. code-block:: cmake

    find_package(onnx_light_cuda CONFIG REQUIRED)
    target_link_libraries(app PRIVATE onnx_light_cuda::ml_cuda_compute)
