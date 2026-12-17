# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.2.15] – Unreleased

### Changed

- Require onnx-light 0.2.15.

### Added

- CUDA Qwen3 operators in FLOAT16, FLOAT32 and BFLOAT16: `Attention` with GQA
  and KV caches, `RotaryEmbedding`, `RMSNormalization`,
  `com.microsoft::SkipSimplifiedLayerNormalization`, `MatMul`, `Sigmoid`, `Mul`,
  `Gather`, `Transpose`, `Expand` and `Cast`, plus host INT64 shape `Concat`.
  Compute and ONNX wrappers are split by operator; cuBLAS is statically linked.
- `tools_ol_cuda.run_qwen` for CUDA prefill and cached decoding, and numerical tests of
  all three floating types. Optional host control tensors in `make_runtime_context`.
- `tools_ol_cuda.benchmark_model` and `tools_ol_cuda.benchmark_model_generate` benchmark
  local ONNX LLMs against ONNX Runtime CUDA, with progress on stderr by default.
  Both use the model's native precision and never download or convert models.
- CUDA model optimization fuses static transposed MatMul weights into cuBLAS
  transpose operations; cached decode attention avoids score-matrix allocation.
- `ml_cuda_compute/include` mirrors `ml_cuda_compute/src`: one header per operator.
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
