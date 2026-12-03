# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.1.0] – Unreleased

### Added

- Initial project structure mirroring onnx-light-cpu: `ml_cuda_compute` (CUDA kernels),
  `lib_onnx_light_cuda_kernels` (onnx-light registration) and the `onnx_light_cuda`
  Python package.
- CUDA `Abs` kernel for FLOAT, DOUBLE, FLOAT16, BFLOAT16, INT8, INT16, INT32 and INT64,
  registered globally for every visible GPU or on one GPU `RuntimeContext`.
- `CudaArena`, a `cudaMalloc`-backed `DeviceArena` in C++ and Python, and the
  `make_runtime_context`, `to_device` and `to_host` helpers.
- Host/device element op `ml_cuda_compute::AbsValue` and C++/Python tests runnable
  without a GPU; GPU tests skip when no device is visible.
- Sphinx documentation (Python API, C++ API through Doxygen/Breathe, gallery).
- GitHub workflows: CI, clang-format, style, typing, ASan+UBSan, pixi, docs,
  release wheels (cibuildwheel) and standalone C++ archives; dependabot.
- Examples with PyTorch CUDA tensors and onnx-light device tensors as model inputs
  and outputs, without host copies.
