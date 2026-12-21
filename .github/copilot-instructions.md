# Copilot instructions

## Layout

- `ml_cuda_compute/`: CUDA kernels (`.cu`) and every CUDA runtime call, with no
  onnx-light dependency. The CUDA runtime is linked statically.
- `onnx_light_cuda/kernels/`: onnx-light `KernelBase` wrappers registered for GPU
  devices. These files are plain C++ and must not include CUDA headers.
- `onnx_light_cuda/memory/`: `CudaArena` and host/device transfer helpers.
- `onnx_light_cuda/onnx_py/_cudaregister.cc`: nanobind bindings.
- `ml_cuda_compute/tests/`: GoogleTest tests with no onnx-light dependency.
- `unittests/cc/onnx_light_cuda/`: GoogleTest integration tests, built only with
  `ONNX_LIGHT_CUDA_WITH_ONNX_LIGHT`. C++ tests needing a GPU skip when
  `ml_cuda_compute::DeviceCount()` returns 0.
- `unittests/python/`: pytest tests; GPU tests skip without a device. Keep
  tests runnable on CPU-only runners (CI has no GPU) and avoid mocks.
- `docs/`: Sphinx documentation, C++ API through Doxygen and Breathe;
  `docs/examples/plot_*.py` must skip GPU work when `device_count() == 0`.

## Build

```bash
python setup.py build_ext --inplace --cpp-tests --onnx-light-source
```

`setup.py` compiles only for the local GPU by default; add `--cuda-portable`
(or set `-DCMAKE_CUDA_ARCHITECTURES` in `CMAKE_ARGS`) when no GPU is visible.

## C++ formatting (clang-format)

C++ and CUDA sources are formatted with `clang-format` using the repository's
[`.clang-format`](../.clang-format) (LLVM style, 100-column limit):

```bash
find . \( -name "*.cu" -o -name "*.cc" -o -name "*.h" -o -name "*.hpp" \) \
  | grep -v ".git" | grep -v "^./build" \
  | xargs clang-format -i
```

## Python formatting (Ruff and Black)

```bash
ruff check . && ruff format . && black .
```
