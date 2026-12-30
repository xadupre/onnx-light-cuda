onnx-light-cuda
===============

.. image:: https://github.com/xadupre/onnx-light-cuda/actions/workflows/cq_fuzz.yml/badge.svg
   :target: https://github.com/xadupre/onnx-light-cuda/actions/workflows/cq_fuzz.yml
   :alt: Fuzz

.. image:: https://github.com/xadupre/onnx-light-cuda/actions/workflows/cq_asan_ubsan.yml/badge.svg
   :target: https://github.com/xadupre/onnx-light-cuda/actions/workflows/cq_asan_ubsan.yml
   :alt: ASan/UBSan

Version |release|. Last generated on |today|.

CUDA-accelerated kernels for
`onnx-light <https://github.com/xadupre/onnx-light>`_.

The package implements ONNX operators, including Qwen3 transformer operators in
FLOAT16, FLOAT32 and BFLOAT16. A GPU ``RuntimeContext`` keeps data inputs,
intermediates and outputs in device memory. Shape and axes control tensors may
remain on the host when enabled on the context.

The kernels can be registered with onnx-light or used directly from C++ through
the standalone ``ml_cuda_compute`` library. See :doc:`getting_started` to build
the package and run your first model, :doc:`technical_details` for CUDA design
choices, :doc:`byop` for the operator catalogue, :doc:`api/index` for the
public interfaces, :doc:`examples` for runnable examples, and
:doc:`next_steps/index` for upcoming work.

Unless stated otherwise, run shell commands from the repository root.

Registering the optimized kernels
---------------------------------

Python
~~~~~~

:func:`onnx_light_cuda.make_runtime_context` registers the shipped kernels on
the new GPU context by default. To register them process-wide for all visible
CUDA devices instead, call :func:`onnx_light_cuda.register_kernels` before
running any sessions that should use them:

.. code-block:: python

   import onnx_light_cuda as olc

   olc.register_kernels()
   context = olc.make_runtime_context(device_index=0, register=False)

C++
~~~

Link ``onnx_light_cuda::lib_onnx_light_cuda_kernels`` and register the kernels
before running onnx-light sessions on a GPU:

.. code-block:: cpp

   #include <onnx_light_cuda/kernels/register_kernels.h>

   int main() {
     onnx_light_cuda::RegisterAllKernels();
   }

The native integration is built with ``-DONNX_LIGHT_CUDA_WITH_ONNX_LIGHT=ON``.

.. toctree::
   :maxdepth: 1
   :caption: Contents

   getting_started
   technical_details
   byop
   api/index
   examples
   next_steps/index
   changelog
