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

CUDA kernels cover **Qwen3 inference**, including grouped-query attention with
KV caches, rotary embeddings, RMS normalization, fused residual normalization,
matrix multiplication, activations and tensor movement. Numerical kernels support
**FLOAT16, FLOAT32 and BFLOAT16**, with FLOAT32 accumulation. `Abs` also supports
DOUBLE and signed integers. Data inputs, intermediates and outputs stay on the GPU.

Binary elementwise CUDA kernels cover arithmetic (`Add`, `Sub`, `Mul`, `Div`,
`Pow`, `Mod`), comparisons, boolean logic, integer bitwise operations, and
`PRelu`, `SwiGLU` and `GeGLU`. Supported input types depend on the operator;
string tensors are not supported on the GPU.

`com.microsoft::MatMulNBits` (opset 1) supports symmetric 2-, 4- and 8-bit
weights in blocks of 32 for prefill and decode. Packed UINT8 weights and their
scales stay on the GPU. Activations and scales use the same type (FLOAT16,
FLOAT32 or BFLOAT16); accumulation uses FLOAT32. Explicit zero points, group
indices, bias and nondefault accuracy levels are not supported.

Current development version: **0.2.16**. See the [changelog](CHANGELOGS.md).

## Build from source

Prerequisites:

- CUDA toolkit ≥ 12 (`nvcc`) and an NVIDIA driver to run the kernels
- C++20 compiler, CMake ≥ 3.24, Python ≥ 3.12
- onnx-light 0.2.16 built from a sibling checkout (`../onnx-light`) or selected by `PYTHONPATH`

```bash
python setup.py build_ext --inplace --cpp-tests --onnx-light-source
PYTHONPATH=$PWD:$PYTHONPATH python -m pytest unittests
```

`setup.py` builds only for the architectures of the CUDA GPUs visible on this
machine, so it needs a GPU. Pass `--cuda-portable` to build for the default
list instead, which works without a GPU: Ada (`sm_89`) and every later major
architecture supported by the toolkit, with PTX for the newest one (with CUDA
13: `sm_89`, `sm_90`, `sm_100`, `sm_110`, `sm_120`, `compute_120`):

```bash
python setup.py build_ext --inplace --cpp-tests --onnx-light-source --cuda-portable
```

Architectures set in `CMAKE_ARGS` with `-DCMAKE_CUDA_ARCHITECTURES` are kept
unless `--cuda-native` is passed. A direct CMake build, as used by `pip` and the
release wheels, uses the default list; set
`-DONNX_LIGHT_CUDA_NATIVE_ARCHITECTURES=ON` to target this machine's GPUs.
`onnx_light_cuda.compiled_architectures()` (C++:
`ml_cuda_compute::CompiledArchitectures()`) returns the list a build was
compiled for.

The fatbinary holding every architecture is compressed with nvcc
`--compress-mode=size` (`-Xfatbin=-compress-all` before CUDA 12.8); the driver
decompresses only the image matching the GPU when the module loads. Set
`-DONNX_LIGHT_CUDA_FATBIN_COMPRESSION` to `speed`, `balance`, `default`, or
`none` to change it.

For Pixi builds, run `pixi install --locked -e dev` to use the committed
dependencies. After changing `pixi.toml`, run `pixi lock` and commit the updated
`pixi.lock`. The scheduled update workflow proposes lockfile-only changes
within the manifest constraints, including CUDA 13.0. The repository's Actions
settings must allow GitHub Actions to create pull requests.

The CUDA runtime is linked statically. cuBLASLt implements matrix multiplication
and is linked statically on Linux; on Windows, the cuBLAS DLLs must be on `PATH`.
cuBLASLt allocates no data buffers: its workspace comes from the context's arena.
Like every CUDA kernel, its code is loaded into device memory once per process
(lazily by default, about 2 MiB), outside any arena.

Core CI builds and tests the onnx-light integration on Linux and the standalone
`ml_cuda_compute` library on Windows. The macOS job runs the Python model
optimization and release-helper tests without building CUDA, which is not
available on macOS. In the native CUDA jobs, tests that require a GPU skip on
hosted runners.

### Numerical checks without a GPU

The separate cuda4cpu CI job executes the standalone C++ compute tests on a
CPU, including a comparison of fused RMS normalization against a double-precision
host reference. To reproduce it on Linux x86-64 with glibc 2.39+, install
[cuda4cpu 0.7.0](https://github.com/javier-cabezas/cuda4cpu/releases/tag/v0.7.0),
GCC 14+, Ninja and CMake 4.1+. Set `CUDA4CPU_PREFIX` to the cuda4cpu installation
directory, then run from the repository root:

```bash
cmake -S "$PWD" -B "$PWD/build/cuda4cpu" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$CUDA4CPU_PREFIX/lib/cuda4cpu/toolkit/cuda4cpu.cmake" \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DONNX_LIGHT_CUDA_BUILD_PYTHON=OFF \
  -DONNX_LIGHT_CUDA_BUILD_TESTS=ON \
  -DONNX_LIGHT_CUDA_INSTALL=OFF
cmake --build "$PWD/build/cuda4cpu" --parallel "$(nproc)"
ctest --test-dir "$PWD/build/cuda4cpu" --output-on-failure --no-tests=error
CUDA4CPU_SCHEDULE=reverse ctest --test-dir "$PWD/build/cuda4cpu" \
  --output-on-failure --no-tests=error
```

This build needs neither NVIDIA's toolkit nor onnx-light. The CPU results can
catch numerical regressions but do not verify GPU-specific rounding or behavior.

### Fuzzing

Core CI runs a GPU-free Clang libFuzzer smoke test with ASan and UBSan.
The [fuzzing guide](fuzz/README.md) lists the covered kernels and shows how to
run the host and CUDA/CPU differential harnesses locally or on a GPU runner.

## Software bill of materials

The [CycloneDX inventory](sbom.cdx.json) lists the bundled native libraries and
the external `onnx-light` dependency. Python wheels embed a copy at
`.dist-info/sboms/sbom.cdx.json` with the wheel's distribution name, full package
version, and versioned PyPI package URL. The release workflow validates each
wheel's embedded SBOM against the CycloneDX schema and wheel metadata before upload.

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

# GPU0 context with a CUDA-backed arena and the CUDA kernels registered.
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
The CUDA kernels and transfer helpers require nonempty device buffers to be backed
by CUDA device memory on the corresponding `GPU<i>`.
With the default native arena, kernels do not block the host to report invalid
data such as an out-of-bounds `Gather` index or an integer division by zero:
`synchronize()` or `to_host()` raises the error afterwards. Contexts using a
Python arena still raise it from `session.run`.

Registration functions:

| Function | Scope |
| --- | --- |
| `register_kernels()` / `register_kernels_global()` | process-wide, every visible GPU |
| `register_kernel_global(domain, op_type)` | one operator, process-wide |
| `register_kernels_for_session(context)` | one GPU `RuntimeContext` |
| `register_kernel_for_session(context, domain, op_type)` | one operator, one context |

`registered_kernels()` lists the inventory without a GPU, and
`set_kernel_usage_recording` / `used_kernel_names` report which kernels ran.

### Qwen3

From a source checkout, run prefill followed by cached decoding:

```bash
PYTHONPATH=$PWD:$PYTHONPATH python -m tools_ol_cuda.run_qwen /path/to/qwen3/model.onnx --steps 2
```

The runner uploads weights and data inputs once as appropriate, keeps KV caches
on CUDA, and checks that every output resides on the GPU. Only small shape/axes
control tensors remain on the host (`allow_host_tensors=True`); data kernels
reject host inputs rather than falling back to CPU computation.
`optimize_model_for_cuda(model)` fuses `MatMul` operations whose right-hand
operand is an exclusive transpose of a static 2-D initializer. cuBLAS consumes
the original weight with a transpose flag, so the large transposed weight is
never materialized or copied for each inference. It also fuses unshared
`Sigmoid` → `Mul` → `Mul` SwiGLU blocks without changing the rounding of their
intermediate values.

### CUDA model benchmarks

From the source checkout, benchmark a local ONNX LLM with past/present KV caches
against ONNX Runtime's CUDA provider (`onnxruntime-gpu`). Keep any external
weights next to the model.

The forward-pass benchmark reports median prefill and one-token decode latency
and checks logits and KV caches against the ORT reference at the model's native
precision (FLOAT or FLOAT16 logits):

```bash
PYTHONPATH=$PWD:$PYTHONPATH python -m tools_ol_cuda.benchmark_model /path/to/model.onnx \
    --allow-mismatch
```

For generation, use an onnx-light version that provides the unified
`benchmark` command. It compares greedy token selection over several steps,
keeping each runtime's KV caches on CUDA and reporting decode latency per token:

```bash
python -m onnx_light benchmark /path/to/model.onnx \
    --mode generate --device cuda --register onnx_light_cuda \
    --prefill-length 256 --new-tokens 10 --warmup 2 --repeat 10
```

Pass `--no-compare` to the unified command to run without `onnxruntime-gpu`.

Pass `--optimize-cuda` to either benchmark to fuse static weight transposes
and SwiGLU blocks and omit unused optional RMS outputs for onnx-light-cuda.
ONNX Runtime still receives the original graph, and neither benchmark
rewrites the model files.
For greedy generation, add `--last-token-logits` to project only the final
token through a compatible CUDA LM head. This leaves KV caches unchanged.
ONNX Runtime still computes all logits, so timings compare the time to generate
the same tokens, not the time to compute the same output tensors.

Both benchmarks print progress on stderr by default, and `--quiet` keeps
only the final report on stdout. In the forward-pass benchmark, the first
warmup also supplies the outputs for validation. CUDA kernel usage is
recorded during validation, not throughout timed passes. With `--warmup 0`,
the forward benchmark still performs one untimed validation run.
Ctrl+C stops its active benchmark worker.
The CUDA runner releases intermediates at their last use and disables arena
block retention by default. To reuse small buffers and reduce allocation calls
in generation, try `--cuda-arena-retention-mib 1`. This caps the native arena's
free list, not its total memory use. For your own native context, pass
`retention_cap` in bytes to `make_runtime_context()`.
Arena statistics include `MatMul` workspaces but exclude memory cached by
CUDA's memory pool and loaded kernel code.

### Transformer operator coverage

`Shape`, `Reshape`, `Squeeze` and `Unsqueeze` reuse onnx-light's device-independent
kernels. `Concat`, `Gather` and `Slice` can process host INT64 shape vectors or
device data. `Range` reads INT64 scalar bounds and generates its output on the GPU.
`Cast` supports conversions between the three floating types, INT64-to-float
positions and INT64-to-BOOL masks.

The unfused decoder path supports batched `MatMul`, `Softmax`, `ReduceMean`,
`Sqrt`, `Cos`, `Sin`, `Neg`, `Where`, `Tile`, and the optimizer's
`intermediate:HalfRotaryEmbedding` function. `Softmax` and `ReduceMean` accumulate
in FLOAT32 for FLOAT32, FLOAT16 and BFLOAT16 inputs.

`RotaryEmbedding` takes pre-gathered sin/cos caches. `Attention` supports
rank-3/rank-4 Q/K/V, GQA, causal and boolean/additive masks, optional past caches
and present-cache outputs. Its softmax uses FLOAT32 and requires `softcap=0`.
At up to 8192 keys, prefill and decode use fused attention without allocating a
full score matrix.

## C++

`lib_onnx_light_cuda_kernels` exposes `onnx_light_cuda::RegisterAllKernels`,
`RegisterAllKernelsForSession`, `AbsKernel` and `CudaArena`
(`onnx_light_cuda/memory/cuda_arena.h`), a `DeviceArena` backed by CUDA's
legacy-default-stream memory pool where supported (`cudaMalloc` otherwise).
The kernels themselves live in `ml_cuda_compute`, which has no onnx-light
dependency.

## Tests

`python -m pytest unittests` and the C++ tests built by `--cpp-tests` run
without a GPU: the tests needing a device skip themselves.

Only `ml_cuda_compute/tests/` is built when
`ONNX_LIGHT_CUDA_BUILD_TESTS=ON` and `ONNX_LIGHT_CUDA_WITH_ONNX_LIGHT=OFF`.
Enabling `ONNX_LIGHT_CUDA_WITH_ONNX_LIGHT` also builds `unittests/cc/onnx_light_cuda/`.

The C++ tests are linked into two executables, `test_ml_cuda_compute` and
`test_onnx_light_cuda`. They use precompiled headers unless a `sccache` or
`ccache` compiler launcher is configured; set `ONNX_LIGHT_CUDA_USE_PCH` to
force either behaviour.

## Documentation

The documentation workflow uses cuda4cpu to run the CUDA gallery examples
on a CPU-only runner, without NVIDIA's toolkit. The PyTorch interoperability
example still needs a real CUDA device and is skipped on that runner.

To build locally on a CPU, use the cuda4cpu prerequisites and `CUDA4CPU_PREFIX`
from [Numerical checks without a GPU](#numerical-checks-without-a-gpu). Build
onnx-light first as described above and make sure Doxygen is available.

```bash
pip install breathe matplotlib ml_dtypes myst-parser pydata-sphinx-theme "sphinx>=7" sphinx-copybutton sphinx-gallery
CMAKE_ARGS="-DCMAKE_TOOLCHAIN_FILE=\"$CUDA4CPU_PREFIX/lib/cuda4cpu/toolkit/cuda4cpu.cmake\" -DCMAKE_CUDA_ARCHITECTURES=75" \
  CMAKE_BUILD_PARALLEL_LEVEL="$(nproc)" \
  python setup.py build_ext --inplace --onnx-light-source --build-temp build/docs-cuda4cpu
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" sphinx-build -W -b html docs dist/html
```

`pixi run -e docs build-doc` remains available for builds with NVIDIA's toolkit.
