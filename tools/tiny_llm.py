#!/usr/bin/env python3
"""Compare LLM prefill and one-token decode on ONNX Runtime CUDA and onnx-light-cuda.

The FLOAT/FLOAT16 tensors of the model can be converted to FLOAT, FLOAT16 or
BFLOAT16 when requested. Every run uses the prompt and all KV caches produced by
the ONNX Runtime CUDA reference at the source precision. Inputs are copied to the
GPU once and outputs stay on the GPU: the timings only measure the forward pass
(ONNX Runtime through IOBinding, onnx-light-cuda followed by a device
synchronization).

Example: ``python -m tools.tiny_llm model.onnx --dtype float16 bfloat16 -v``.
"""

from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

DTYPES = ("float32", "float16", "bfloat16")
# Tolerances cover the accumulated rounding of each precision.
TOLERANCES = {"float32": (3e-5, 3e-5), "float16": (1e-2, 5e-2), "bfloat16": (5e-2, 5e-1)}
BACKENDS = ("onnxruntime", "onnx-light-cuda")
CACHE_INPUT = re.compile(r"past_key_values\.(\d+)\.(key|value)")
TOKEN_INPUTS = ("input_ids", "position_ids", "attention_mask")
FLOAT_TYPES = {"float32": 1, "float16": 10, "bfloat16": 16}


def _progress(verbose, message, *, level=1):
    if verbose >= level:
        print(f"[tiny_llm] {message}", file=sys.stderr, flush=True)


def _numpy_dtype(dtype):
    if dtype == "bfloat16":
        import ml_dtypes

        return np.dtype(ml_dtypes.bfloat16)
    return np.dtype(dtype)


def _source_dtype(model):
    from onnx_light.onnx import TensorProto, load

    graph = load(str(model), load_external_data=False).graph
    logits = next((value for value in graph.output if value.name == "logits"), None)
    if logits is not None and logits.type.HasField("tensor_type"):
        elem_type = logits.type.tensor_type.elem_type
        if elem_type == TensorProto.FLOAT:
            return "float32"
        if elem_type == TensorProto.FLOAT16:
            return "float16"
    raise ValueError("The source model must have a FLOAT or FLOAT16 logits output.")


def _model_path(model, directory, dtype, source_dtype):
    return model if dtype == source_dtype else directory / f"model-{dtype}.onnx"


def _convert_model(model, destination, dtype, source_dtype):
    """Stores a copy of the model whose ``source_dtype`` tensors use ``dtype``."""
    from onnx_light.onnx import load, numpy_helper, save

    source, target = FLOAT_TYPES[source_dtype], FLOAT_TYPES[dtype]
    converted = load(str(model), load_external_data=True)
    graph = converted.graph
    for value in [*graph.input, *graph.output, *graph.value_info]:
        if value.type.HasField("tensor_type") and value.type.tensor_type.elem_type == source:
            value.type.tensor_type.elem_type = target

    def cast(tensor):
        array = numpy_helper.to_array(tensor).astype(np.float32).astype(_numpy_dtype(dtype))
        return numpy_helper.from_array(array, name=str(tensor.name))

    initializers = [cast(t) if t.data_type == source else t for t in graph.initializer]
    del graph.initializer[:]
    graph.initializer.extend(initializers)
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("t") and attribute.t.data_type == source:
                attribute.t.CopyFrom(cast(attribute.t))
            if node.op_type == "Cast" and attribute.name == "to" and attribute.i == source:
                attribute.i = target
    save(
        converted,
        str(destination),
        save_as_external_data=True,
        location=f"{destination.name}.data",
        size_threshold=1024,
    )


def _ort_session(model):
    import onnxruntime as ort

    return ort.InferenceSession(str(model), providers=["CUDAExecutionProvider"])


class _OrtRunner:
    """Runs ONNX Runtime CUDA with device-resident inputs and outputs."""

    def __init__(self, model, feeds, names):
        import onnxruntime as ort

        self.session = _ort_session(model)
        self.names = names
        self.binding = self.session.io_binding()
        self.values = []
        for name, value in feeds.items():
            if value.dtype == _numpy_dtype("bfloat16"):
                # NumPy has no bfloat16: allocate the CUDA buffer by ONNX type, copy the bits.
                ortvalue = ort.OrtValue.ortvalue_from_shape_and_type(
                    value.shape, FLOAT_TYPES["bfloat16"], "cuda", 0
                )
                ortvalue.update_inplace(np.ascontiguousarray(value).view(np.uint16))
            else:
                ortvalue = ort.OrtValue.ortvalue_from_numpy(value, "cuda", 0)
            self.values.append((name, ortvalue))
            self.binding.bind_ortvalue_input(name, ortvalue)
        for name in names:
            self.binding.bind_output(name, "cuda", 0)

    def run(self):
        self.session.run_with_iobinding(self.binding)
        self.binding.synchronize_outputs()

    def outputs(self):
        values = self.binding.get_outputs()
        if all(value.data_type() != "tensor(bfloat16)" for value in values):
            return [value.numpy() for value in values]
        # NumPy cannot wrap bfloat16 OrtValues: rerun once into host buffers and read the bits.
        import ctypes

        import onnxruntime as ort

        binding = self.session.io_binding()
        for name, value in self.values:
            binding.bind_ortvalue_input(name, value)
        host = []
        for name, value in zip(self.names, values, strict=True):
            if value.data_type() == "tensor(bfloat16)":
                shape = value.shape()
                buffer = ort.OrtValue.ortvalue_from_shape_and_type(
                    shape, FLOAT_TYPES["bfloat16"], "cpu", 0
                )
                binding.bind_ortvalue_output(name, buffer)
                host.append((shape, buffer))
            else:
                binding.bind_output(name, "cpu")
                host.append(None)
        self.session.run_with_iobinding(binding)
        results = []
        for item, value in zip(host, binding.get_outputs(), strict=True):
            if item is None:
                results.append(value.numpy())
                continue
            shape, buffer = item
            raw = ctypes.string_at(buffer.data_ptr(), int(np.prod(shape)) * 2)
            results.append(np.frombuffer(raw, np.uint16).view(_numpy_dtype("bfloat16")))
            results[-1] = results[-1].reshape(shape)
        return results


class _CudaRunner:
    """Runs onnx-light-cuda with every data tensor on the GPU."""

    def __init__(self, model, feeds, names):
        from onnx_light import onnx_lib
        from onnx_light.onnx_py._onnxpykernels import runtime

        import onnx_light_cuda as olc

        self.olc = olc
        self.names = names
        proto = olc.optimize_model_for_cuda(onnx_lib.load(str(model), load_external_data=False))
        opset = next(o.version for o in proto.opset_import if o.domain in ("", "ai.onnx"))
        self.context = olc.make_runtime_context(opset=opset, allow_host_tensors=True)
        olc.set_kernel_usage_recording(self.context, True)
        for initializer in proto.graph.initializer:
            # Shape kernels (Reshape, Unsqueeze) read small INT64 control tensors on the host.
            if initializer.data_type == 7:
                tensor = runtime.tensor_from_proto(initializer)
            else:
                array = onnx_lib.numpy_helper.to_array(
                    initializer, base_dir=str(Path(model).resolve().parent)
                )
                tensor = olc.to_device(self.context, array, initializer.name)
            self.context.put(initializer.name, tensor, "initializer")
        for name, value in feeds.items():
            self.context.put(name, olc.to_device(self.context, value, name), "input")
        self.session = runtime.RuntimeSession(proto)

    def run(self):
        self.session.run(self.context)
        self.olc.synchronize()

    def outputs(self):
        return [self.olc.to_host(self.context.get(name)) for name in self.names]

    def check_kernels(self):
        names = sorted(set(self.olc.used_kernel_names(self.context)))
        cpu = [name for name in names if not name.startswith("onnx_light_cuda::")]
        if cpu:
            raise AssertionError(f"Unexpected CPU data kernels: {cpu}")


def _prepare_inputs(model, directory, prompt_length, dtypes, source_dtype, verbose=0):
    for dtype in dtypes:
        if dtype != source_dtype:
            _progress(verbose, f"Converting model to {dtype}", level=2)
            _convert_model(
                model, _model_path(model, directory, dtype, source_dtype), dtype, source_dtype
            )
    _progress(verbose, "Reference: initializing ONNX Runtime CUDA session", level=2)
    session = _ort_session(model)
    inputs = {value.name: value for value in session.get_inputs()}
    output_metadata = {value.name: value for value in session.get_outputs()}
    if not set(TOKEN_INPUTS).issubset(inputs) or "logits" not in output_metadata:
        raise ValueError("Expected input_ids, position_ids, attention_mask and logits.")
    if any(inputs[name].type != "tensor(int64)" for name in TOKEN_INPUTS):
        raise ValueError("Token, position and attention mask inputs must be INT64.")
    source_type = "tensor(float)" if source_dtype == "float32" else "tensor(float16)"
    cache_dtype = _numpy_dtype(source_dtype)
    cache_shapes = {}
    cache_outputs = {}
    layers = {}
    for name, metadata in inputs.items():
        if name in TOKEN_INPUTS:
            continue
        match = CACHE_INPUT.fullmatch(name)
        if match is None:
            raise ValueError(f"Unsupported model input: {name}")
        layer, kind = match.groups()
        present = f"present.{layer}.{kind}"
        if present not in output_metadata or output_metadata[present].type != source_type:
            raise ValueError(f"Missing {source_type} output {present} for {name}.")
        shape = metadata.shape
        if (
            metadata.type != source_type
            or len(shape) != 4
            or any(not isinstance(shape[i], int) or shape[i] <= 0 for i in (1, 3))
        ):
            raise ValueError(
                f"{name} must be {source_type} [batch, heads, past_length, head_size]"
            )
        cache_shapes[name] = (1, shape[1], 0, shape[3])
        cache_outputs[name] = present
        layers.setdefault(layer, set()).add(kind)
    if not layers or any(kinds != {"key", "value"} for kinds in layers.values()):
        raise ValueError("Expected past key and value inputs for every cache layer.")
    vocab_size = output_metadata["logits"].shape[-1]
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("logits must have a static positive vocabulary size")
    names = ["logits", *cache_outputs.values()]
    prefill = {
        "input_ids": np.random.default_rng(42).integers(
            0, vocab_size, size=(1, prompt_length), dtype=np.int64
        ),
        "position_ids": np.arange(prompt_length, dtype=np.int64)[None, :],
        "attention_mask": np.ones((1, prompt_length), dtype=np.int64),
        **{name: np.empty(shape, dtype=cache_dtype) for name, shape in cache_shapes.items()},
    }
    _progress(verbose, "Reference: running prefill", level=2)
    logits, *cache = expected = session.run(names, prefill)
    decode = {
        "input_ids": np.argmax(logits[:, -1:, :], axis=-1).astype(np.int64),
        "position_ids": np.array([[prompt_length]], dtype=np.int64),
        "attention_mask": np.ones((1, prompt_length + 1), dtype=np.int64),
        **dict(zip(cache_outputs, cache, strict=True)),
    }
    _progress(verbose, "Reference: running decode", level=2)
    decode_expected = session.run(names, decode)
    for phase, feeds, outputs in (
        ("prefill", prefill, expected),
        ("decode", decode, decode_expected),
    ):
        np.savez(directory / f"{phase}-inputs.npz", **feeds)
        np.savez(directory / f"{phase}-expected.npz", **dict(zip(names, outputs, strict=True)))


def _measure_backend(
    backend,
    model,
    directory,
    repeat,
    warmup,
    dtype,
    source_dtype,
    allow_mismatch=False,
    verbose=0,
):
    runner_type = _OrtRunner if backend == "onnxruntime" else _CudaRunner
    path = _model_path(model, directory, dtype, source_dtype)
    # The reference runs at the source precision, which bounds the reachable accuracy.
    rtol, atol = (
        max(pair) for pair in zip(TOLERANCES[dtype], TOLERANCES[source_dtype], strict=True)
    )
    results = {}
    mismatches = {}
    for phase in ("prefill", "decode"):
        label = f"{backend} {dtype} {phase}"
        _progress(verbose, f"{label}: preparing inputs and validating outputs", level=2)
        with np.load(directory / f"{phase}-inputs.npz", allow_pickle=False) as archive:
            source = _numpy_dtype(source_dtype)
            feeds = {
                name: (
                    value.astype(np.float32).astype(_numpy_dtype(dtype))
                    if value.dtype == source
                    else value
                )
                for name, value in archive.items()
            }
        with np.load(directory / f"{phase}-expected.npz", allow_pickle=False) as archive:
            expected = {name: archive[name] for name in archive.files}
        names = list(expected)
        try:
            runner = runner_type(path, feeds, names)
            runner.run()
        except Exception as error:
            if backend != "onnxruntime" or dtype == source_dtype:
                raise
            # ONNX Runtime's CUDA provider lacks some kernels, e.g. BFLOAT16 Attention.
            return {"unsupported": str(error).strip().splitlines()[0][:100]}
        if backend == "onnx-light-cuda":
            runner.check_kernels()
        counts = {"logits": 0, "KV cache": 0}
        totals = {"logits": 0, "KV cache": 0}
        for name, result in zip(names, runner.outputs(), strict=True):
            reference = expected[name].astype(np.float32)
            if result.shape != reference.shape or result.dtype != _numpy_dtype(dtype):
                raise AssertionError(
                    f"{label} {name}: {result.shape}/{result.dtype} != {reference.shape}/{dtype}"
                )
            result = result.astype(np.float32)
            if allow_mismatch:
                group = "logits" if name == "logits" else "KV cache"
                close = np.isclose(result, reference, rtol=rtol, atol=atol, equal_nan=True)
                counts[group] += close.size - int(np.count_nonzero(close))
                totals[group] += close.size
            else:
                np.testing.assert_allclose(
                    result, reference, rtol=rtol, atol=atol, err_msg=f"{label} {name}"
                )
            if name == "logits":
                results[f"{phase}_error"] = float(np.abs(result - reference).max())
                same_token = np.array_equal(
                    result[:, -1].argmax(axis=-1), reference[:, -1].argmax(axis=-1)
                )
        if any(counts.values()):
            mismatches[phase] = {"counts": counts, "totals": totals, "same_token": same_token}
        if warmup:
            _progress(verbose, f"{label}: {warmup} warmup runs", level=2)
        for _ in range(warmup):
            runner.run()
        _progress(verbose, f"{label}: {repeat} timed runs", level=2)
        samples = []
        for _ in range(repeat):
            started = perf_counter()
            runner.run()
            samples.append(perf_counter() - started)
        results[phase] = float(np.median(samples)) * 1000
        del runner
    if mismatches:
        results["mismatches"] = mismatches
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", type=Path, help="FP32 or FP16 ONNX LLM with past/present KV caches"
    )
    parser.add_argument("--prompt-length", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Show benchmark progress on stderr; repeat (-vv) for phase details",
    )
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Report numerical tolerance violations without skipping timing",
    )
    parser.add_argument(
        "--dtype",
        nargs="+",
        choices=DTYPES,
        help="Precisions to benchmark (default: model precision)",
    )
    args = parser.parse_args(argv)
    if min(args.prompt_length, args.repeat) <= 0:
        parser.error("prompt length and repeat must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")

    model = args.model.resolve(strict=True)
    _progress(args.verbose, f"Reading model {model}")
    source_dtype = _source_dtype(model)
    dtypes = list(dict.fromkeys(args.dtype or [source_dtype]))
    with TemporaryDirectory(prefix="onnx-light-cuda-tiny-llm-") as workdir:
        directory = Path(workdir)
        # Preparation and each timed backend have separate processes and CUDA contexts.
        _progress(args.verbose, "Preparing ONNX Runtime CUDA reference")
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
            pool.submit(
                _prepare_inputs,
                model,
                directory,
                args.prompt_length,
                dtypes,
                source_dtype,
                args.verbose,
            ).result()
        input_shapes = {}
        for phase in ("prefill", "decode"):
            with np.load(directory / f"{phase}-inputs.npz", allow_pickle=False) as archive:
                input_shapes[phase] = {name: archive[name].shape for name in archive.files}
        timings = {}
        for index, dtype in enumerate(dtypes):
            backends = BACKENDS if index % 2 == 0 else tuple(reversed(BACKENDS))
            for backend in backends:
                _progress(args.verbose, f"Benchmarking {backend} {dtype}")
                with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
                    timings[dtype, backend] = pool.submit(
                        _measure_backend,
                        backend,
                        model,
                        directory,
                        args.repeat,
                        args.warmup,
                        dtype,
                        source_dtype,
                        args.allow_mismatch,
                        args.verbose,
                    ).result()
    print(
        f"Batch 1, {args.prompt_length} prompt tokens, CUDA, "
        f"{args.warmup} warmups, {args.repeat} runs; median latency."
    )
    for phase, shapes in input_shapes.items():
        print(f"{phase} inputs:")
        for name, shape in list(shapes.items())[:5]:
            print(f"  {name:<24} {shape}")
        if len(shapes) > 5:
            print(f"  ... {len(shapes) - 5} more KV cache inputs")
    reference = f"Max |dlogits| vs ORT {source_dtype}"
    header = f"{'DType':<9} {'Backend':<16} {'Prefill (ms)':>12} {'Decode (ms)':>12}"
    print(f"{header} {reference:>26}")
    for (dtype, backend), result in timings.items():
        label = f"{dtype:<9} {backend:<16}"
        if "unsupported" in result:
            print(f"{label} {'n/a':>12} {'n/a':>12}  ({result['unsupported']})")
            continue
        error = max(result["prefill_error"], result["decode_error"])
        print(f"{label} {result['prefill']:12.3f} {result['decode']:12.3f} {error:26.3g}")
    for (dtype, backend), result in timings.items():
        for phase, mismatch in result.get("mismatches", {}).items():
            groups = ", ".join(
                f"{group}: {count}/{mismatch['totals'][group]}"
                for group, count in mismatch["counts"].items()
            )
            token = "matches" if mismatch["same_token"] else "differs"
            print(
                f"Validation warning: {backend} {dtype} {phase} exceeds tolerance "
                f"({groups}); greedy next token {token}."
            )
    for dtype in dtypes:
        ort, cuda = (timings[dtype, backend] for backend in BACKENDS)
        if "unsupported" not in ort:
            print(
                f"Speedup {dtype} (ORT / onnx-light-cuda): "
                f"prefill {ort['prefill'] / cuda['prefill']:.3f}x, "
                f"decode {ort['decode'] / cuda['decode']:.3f}x"
            )


if __name__ == "__main__":
    main()
