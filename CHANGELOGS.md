# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.3.1] – 2026-12-26

### Changed

- Bump the package version to 0.3.1; onnx-light stays pinned to 0.3.0.

## [0.3.0] – 2026-12-25

### Changed

- Fixed the CUDA tests to compile with the nameless `Tensor` API of onnx-light ([#82](https://github.com/xadupre/onnx-light-cuda/pull/82)).
- Migrated kernels and tests to the slot-based `RuntimeContext` API of onnx-light main ([xadupre/onnx-light#6306](https://github.com/xadupre/onnx-light/pull/6306)): inputs are read with `GetInput(node, i, rt)` instead of `rt.tensors()`.

### Added

- `optimize_model_for_cuda` fuses decomposed RMS normalizations (with an
  optional residual `Add`), float-upcast SwiGLU activations and attentions with
  a concatenated (optionally GQA-repeated) KV cache into `onnx_light_cuda`
  `RMSNormalization`, `SkipSimplifiedLayerNormalization`, `SwiGLU` and
  `Attention` nodes (new `kv_repeats` attribute), and removes `Identity` nodes
  producing graph outputs. This removes about half of the kernel launches per
  decode step of a small Qwen2 model.
- CUDA attention with at most 8192 keys runs one warp per query row with an
  online softmax when there are at least 256 query rows and K/V head widths of
  8, 16 or 32 (16-byte loads for aligned FP16). The single-block kernel splits
  its probability-value product across the block and computes the mask row
  offset once. A 1024-token prefill of a small Qwen2 model drops from 1.48 ms
  to 0.78 ms.

- `CudaArena` reports the memory CUDA's pool keeps cached through onnx-light's
  `DeviceArena::HeldSize()` (Python `held_size`, `backend_cached_size()`), so
  arena capacity is read the same way on CPU and CUDA.
  `ml_cuda_compute::PoolCachedBytes()` and `pool_cached_size()` expose the cache.
  The arena integration is enabled only with onnx-light providing
  `DeviceArena::BackendCachedSize` (xadupre/onnx-light#6274); the pinned
  0.2.16 release does not provide `held_size`.
- The CUDA fatbinary is compressed with nvcc `--compress-mode=size`
  (`ONNX_LIGHT_CUDA_FATBIN_COMPRESSION`), making multi-architecture objects
  several times smaller.
- `compiled_architectures()` (C++ `ml_cuda_compute::CompiledArchitectures()`)
  returns the CUDA architectures the kernels were compiled for.
- CUDA `com.microsoft::MatMulNBits` for symmetric 2-, 4- and 8-bit block-32
  weights with FLOAT16, FLOAT32 or BFLOAT16 activations and FP32 accumulation.
- `MatMul` runs on cuBLASLt with a workspace allocated from the context's arena,
  so cuBLAS no longer reserves device memory outside the arena.
- FP16 `RotaryEmbedding` fast path for full 128-wide heads, and lower per-node
  host overhead with the default native CUDA arena.

### Changed

- `Add` of a dense tensor and a bias repeated across leading axes, such as an
  attention mask broadcast over heads, runs a kernel that indexes the bias with
  one modulo instead of the general broadcast kernel.
- The default CUDA architectures drop `sm_75` and `sm_80` and start at Ada
  (`sm_89`), followed by every later major architecture with PTX for the newest.
- `setup.py build_ext` compiles only for the local GPUs unless
  `--cuda-portable` is passed or `CMAKE_ARGS` sets `CMAKE_CUDA_ARCHITECTURES`.
- With the default native CUDA arena, `Gather` and checked integer `Div`, `Mod`
  and `Pow` no longer block the host: an out-of-bounds index or invalid integer
  result is raised by the next `synchronize()` or `to_host()`. Buffers allocated
  by the native arena skip the per-node CUDA pointer query.
- CUDA prefill and cached decoding for Llama models exported to ONNX with the
  `block` strategy, including batched `MatMul`, device-side KV cache `Concat`,
  and the operators needed for normalization, rotary embeddings and causal masks.
- Broadcasting CUDA binary elementwise operators and fused SwiGLU graph
  optimization that preserves intermediate rounding.
- Benchmark options `--optimize-cuda` to enable CUDA graph optimizations and
  `--last-token-logits` to project only the final token during greedy generation
  with a compatible CUDA LM head.
- `--cuda-native` to build for the architectures of locally visible GPUs.
- CPU execution of CUDA compute tests and documentation examples via `cuda4cpu`.
- CUDA Qwen3 operators in FLOAT16, FLOAT32 and BFLOAT16: `Attention` with GQA
  and KV caches, `RotaryEmbedding`, `RMSNormalization`,
  `com.microsoft::SkipSimplifiedLayerNormalization`, `MatMul`, `Sigmoid`, `Mul`,
  `Gather`, `Transpose`, `Expand` and `Cast`, plus host INT64 shape `Concat`.
  Compute and ONNX wrappers are split by operator.
- `tools_ol_cuda.run_qwen` for CUDA prefill and cached decoding, and numerical tests of
  all three floating types. Optional host control tensors in `make_runtime_context`.
- Forward and generation benchmarks use the unified `python -m onnx_light benchmark`
  command in place of the standalone CUDA benchmark scripts.
- CUDA model optimization fuses static transposed MatMul weights into cuBLAS
  transpose operations; cached decode attention avoids score-matrix allocation.
- `ml_cuda_compute/include` mirrors `ml_cuda_compute/src`: one header per operator.
- Initial project structure mirroring onnx-light-cpu: `ml_cuda_compute` (CUDA kernels),
  `lib_onnx_light_cuda_kernels` (onnx-light registration) and the `onnx_light_cuda`
  Python package.
- CUDA `Abs` kernel for FLOAT, DOUBLE, FLOAT16, BFLOAT16, INT8, INT16, INT32 and INT64,
  registered globally for every visible GPU or on one GPU `RuntimeContext`.
- `CudaArena`, a CUDA-backed `DeviceArena` in C++ and Python, and the
  `make_runtime_context`, `to_device` and `to_host` helpers.
- Host/device element op `ml_cuda_compute::AbsValue` and C++/Python tests runnable
  without a GPU; GPU tests skip when no device is visible.
- Sphinx documentation (Python API, C++ API through Doxygen/Breathe, gallery).
- GitHub workflows: CI, clang-format, style, typing, ASan+UBSan, pixi, docs,
  release wheels (cibuildwheel) and standalone C++ archives; dependabot.
- Examples with PyTorch CUDA tensors and onnx-light device tensors as model inputs
  and outputs, without host copies.

### Changed

- Require onnx-light 0.2.16.
- Use CUDA memory pools by default in `CudaArena` where supported, falling back
  to `cudaMalloc` otherwise.
- Speed up FP16 attention with tiled Tensor Core prefill and split-K decoding
  for long KV caches. Reuse shared K/V tiles across paired GQA heads and reduce
  shared-memory bank conflicts during prefill.
- Speed up FP16 decode KV cache copies and attention masks, and floating-point
  row-bias `Add`.
- Split CUDA binary elementwise compilation by type. The CUDA runtime is linked
  statically; cuBLAS is linked statically on Linux and requires DLLs on Windows.

### Fixed

- Correct low-precision RMS normalization rounding and align FP16 rotary
  embedding rounding with ONNX Runtime CUDA.
- Avoid excessive GPU memory use during long prefill by releasing intermediates,
  limiting arena retention in the benchmark runner, and avoiding a full
  attention score matrix.
- Validate CUDA device memory before kernel launches and host/device transfers.
