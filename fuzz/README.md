# CUDA kernel fuzzing

## Host shapes and launches (no GPU)

From the repository root, with Clang and its libFuzzer, AddressSanitizer and
UndefinedBehaviorSanitizer runtimes:

```bash
mkdir -p build/fuzz/corpus
clang++ -std=c++20 -O1 -g -fno-omit-frame-pointer \
  -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all \
  -I. -Iml_cuda_compute/include fuzz/host_shapes.cc -o build/fuzz/host_shapes
clang++ -std=c++20 -O1 -g -fno-omit-frame-pointer \
  -fsanitize=address,undefined -fno-sanitize-recover=all \
  -I. -Iml_cuda_compute/include fuzz/host_shapes_test.cc -o build/fuzz/host_shapes_test
build/fuzz/host_shapes_test
build/fuzz/host_shapes -seed=57 -runs=10000 -max_len=128 -timeout=5 \
  -artifact_prefix=build/fuzz/ build/fuzz/corpus fuzz/host_seeds
```

This is also the bounded smoke check in `ci-core`. The first corpus directory
receives generated cases; `host_seeds/` contains the checked-in cases. Replay
one case by passing its file path instead of the two corpus directories.

The harness uses the host helpers that the CUDA wrappers and launchers call.
It checks element and byte counts, axis normalization, broadcasting and source
offsets (used by elementwise kernels, Expand and Where), Transpose
permutations and offsets, Tile repeat shapes, Range lengths, the common
grid-stride block count (including Abs), and the tiled 2-D Transpose grid.
Independent wide-integer oracles cover empty/scalar shapes, negative
dimensions and attributes, and limits on ranks, sizes and grid axes without
allocating the generated tensors or launching CUDA kernels.

## Differential CUDA kernels (GPU runner)

Use the [source build](../README.md#build-from-source) or compatible installed
packages. From the repository root:

```bash
PYTHONPATH="$PWD:$PYTHONPATH" python fuzz/device.py --rounds 8
```

The harness enumerates CUDA registrations (46 domain/operator pairs) and
generates small valid inputs, including empty shapes where supported. It checks
that CUDA actually executed the registered kernel and compares output shape,
dtype and values against onnx-light's CPU runtime. Integer, boolean, Abs, Neg
and data-movement results compare exactly; other floats use `atol=rtol=2e-5`
by default, `5e-5` for GeGLU and both MatMul variants, and `1e-4` for Attention.
Abs also exercises signed integers and several floating-point widths.

Coverage includes:

- Elementwise arithmetic, comparisons, logic, bitwise operations, Abs, Cos,
  GeGLU, Neg, PRelu, Sigmoid, Sin, Sqrt and SwiGLU (both domains).
- Cast, Concat, Expand, Gather, Range, Slice, Tile, Transpose and Where.
- Attention, MatMul, ReduceMean, RMSNormalization, RotaryEmbedding and Softmax.
- HalfRotaryEmbedding, MatMulTransposedB, SkipSimplifiedLayerNormalization
  and custom SwiGLU use equivalent graphs of CPU kernels as their references.

Without a visible GPU, the command prints a skip and exits successfully.
When `compute-sanitizer` is on `PATH`, it runs under memcheck and propagates
sanitizer failures. Use `--no-sanitizer` for a numerical-only run, for example
on a host where the debugger interface is unavailable. Each failure reports
the domain, operator and seed; replay with `--op Transpose --seed 42` (omit
`--seed` to use `device_seeds.txt`).
