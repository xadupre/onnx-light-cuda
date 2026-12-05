<p align="center">
  <img src="docs/_static/logo.svg" alt="onnx-light-cuda logo" width="116" height="80">
</p>

# onnx-light-cuda

[![ci-core](https://github.com/xadupre/onnx-light-cuda/actions/workflows/ci_core.yml/badge.svg)](https://github.com/xadupre/onnx-light-cuda/actions/workflows/ci_core.yml)
[![Style](https://github.com/xadupre/onnx-light-cuda/actions/workflows/style.yml/badge.svg)](https://github.com/xadupre/onnx-light-cuda/actions/workflows/style.yml)
[![Typing](https://github.com/xadupre/onnx-light-cuda/actions/workflows/typing.yml/badge.svg)](https://github.com/xadupre/onnx-light-cuda/actions/workflows/typing.yml)
[![clang-format](https://github.com/xadupre/onnx-light-cuda/actions/workflows/clang_format.yml/badge.svg)](https://github.com/xadupre/onnx-light-cuda/actions/workflows/clang_format.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

CUDA kernels for [onnx-light](https://github.com/xadupre/onnx-light), the GPU
counterpart of [onnx-light-cpu](https://github.com/xadupre/onnx-light-cpu).

The project currently ships a single CUDA kernel, **`Abs`**, for FLOAT, DOUBLE,
FLOAT16, BFLOAT16, INT8, INT16, INT32 and INT64. It runs on a `RuntimeContext`
targeting a GPU: inputs, intermediates and outputs stay in device memory.

Current development version: **0.1.0**. See the [changelog](CHANGELOGS.md).

## Build from source

Prerequisites:

- CUDA toolkit ≥ 12 (`nvcc`) and an NVIDIA driver to run the kernels
- C++20 compiler, CMake ≥ 3.24, Python ≥ 3.12
- onnx-light built from a sibling checkout (`../onnx-light`) or selected by `PYTHONPATH`

```bash
python setup.py build_ext --inplace --cpp-tests --onnx-light-source
PYTHONPATH=$PWD:$PYTHONPATH python -m pytest unittests
```

`CMAKE_CUDA_ARCHITECTURES` defaults to `all-major`; set
`CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=native"` to build only for the local GPU.
The CUDA runtime is linked statically, so the binaries only require the driver.

## Usage

```python
import numpy as np
import onnx_light_cuda as olc
from onnx_light.onnx_lib import parser
from onnx_light.onnx_py._onnxpykernels import runtime

model = parser.parse_model(
    '<ir_version: 10, opset_import: ["" : 18]>'
    "agraph (float[N] x) => (float[N] y) { t = Abs(x) y = Abs(t) }"
)

# GPU0 context with a cudaMalloc-backed arena and the CUDA kernels registered.
context = olc.make_runtime_context(device_index=0)
session = runtime.RuntimeSession(model)
context.put("x", olc.to_device(context, np.array([-1, 2, -3], dtype=np.float32)), "input")
session.run(context)
print(olc.to_host(context.get("y")))  # [1. 2. 3.]
```

Device tensors implement DLPack, so `torch.from_dlpack(context.get("y"))` exposes
the output to PyTorch without a copy, and `runtime.Tensor.from_dlpack(x)` wraps a
PyTorch CUDA tensor `x` as an input without a copy. A device output can also feed
another context directly. See the examples in `docs/examples`.

Registration functions:

| Function | Scope |
| --- | --- |
| `register_kernels()` / `register_kernels_global()` | process-wide, every visible GPU |
| `register_kernel_global(domain, op_type)` | one operator, process-wide |
| `register_kernels_for_session(context)` | one GPU `RuntimeContext` |
| `register_kernel_for_session(context, domain, op_type)` | one operator, one context |

`registered_kernels()` lists the inventory without a GPU, and
`set_kernel_usage_recording` / `used_kernel_names` report which kernels ran.

## C++

`lib_onnx_light_cuda_kernels` exposes `onnx_light_cuda::RegisterAllKernels`,
`RegisterAllKernelsForSession`, `AbsKernel` and `CudaArena`
(`onnx_light_cuda/memory/cuda_arena.h`), a `DeviceArena` backed by `cudaMalloc`.
The kernels themselves live in `ml_cuda_compute`, which has no onnx-light
dependency.

## Tests

`python -m pytest unittests` and the C++ tests built by `--cpp-tests` run
without a GPU: the tests needing a device skip themselves.

Only `unittests/cc/ml_cuda_compute/` is built when
`ONNX_LIGHT_CUDA_BUILD_TESTS=ON` and `ONNX_LIGHT_CUDA_WITH_ONNX_LIGHT=OFF`.
Enabling `ONNX_LIGHT_CUDA_WITH_ONNX_LIGHT` also builds `unittests/cc/onnx_light_cuda/`.

## Documentation

```bash
pip install breathe ml_dtypes myst-parser pydata-sphinx-theme "sphinx>=7" sphinx-copybutton sphinx-gallery
PYTHONPATH=$PWD sphinx-build -W -b html docs dist/html
```

Doxygen must be available. `pixi run -e docs build-doc` does the same in the pixi
environment.
