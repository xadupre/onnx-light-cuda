#!/usr/bin/env python3
"""Compare LLM prefill and one-token decode on two CUDA runtimes using a local model.

The model is used at its native FLOAT or FLOAT16 precision. Every run
uses the prompt and all KV caches produced by the ONNX Runtime CUDA reference.
Inputs are copied to the GPU once and outputs stay on the GPU: the timings only
measure the forward pass (ONNX Runtime through IOBinding, onnx-light-cuda followed
by a device synchronization).

With ``--optimize-cuda``, onnx-light-cuda optimizes an in-memory copy;
ONNX Runtime still receives the original model.

Example: ``python -m tools_ol_cuda.benchmark_model model.onnx``.
"""

from __future__ import annotations

import argparse
import re
import sys
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

# Tolerances cover the accumulated rounding of each precision.
TOLERANCES = {"float32": (3e-5, 3e-5), "float16": (1e-2, 5e-2)}
BACKENDS = ("onnxruntime", "onnx-light-cuda")
CACHE_INPUT = re.compile(r"past_key_values\.(\d+)\.(key|value)")
REQUIRED_TOKEN_INPUTS = ("input_ids", "attention_mask")
POSITION_IDS_INPUT = "position_ids"
TOKEN_INPUTS = (*REQUIRED_TOKEN_INPUTS, POSITION_IDS_INPUT)
FLOAT_TYPES = {"float32": 1, "float16": 10, "bfloat16": 16}
VALIDATION_CHUNK_SIZE = 1 << 20


def _progress(verbose, message, *, level=1, name="benchmark_model"):
    if verbose >= level:
        print(f"[{name}] {message}", file=sys.stderr, flush=True)


def _add_progress_options(parser):
    progress = parser.add_mutually_exclusive_group()
    progress.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=1,
        help="Add session details to stderr; -vv also shows each run",
    )
    progress.add_argument(
        "-q",
        "--quiet",
        action="store_const",
        const=0,
        dest="verbose",
        help="Hide benchmark progress on stderr (the final report is still printed)",
    )


def _add_cuda_optimization_option(parser):
    parser.add_argument(
        "--optimize-cuda",
        action="store_true",
        help="Run onnx-light-cuda with an optimized in-memory copy of the graph",
    )


def _send_worker_result(writer, fn, args):
    with writer:
        writer.send(fn(*args))


def _run_in_worker(fn, *args):
    """Run one benchmark stage in a fresh CUDA context and reap it on interruption."""
    ctx = get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    with reader, writer:
        worker = ctx.Process(target=_send_worker_result, args=(writer, fn, args))
        try:
            worker.start()
            writer.close()
            try:
                result = reader.recv()
            except EOFError as error:
                worker.join()
                raise RuntimeError(
                    f"Benchmark worker {fn.__name__} exited with code {worker.exitcode} "
                    "without returning a result."
                ) from error
            worker.join()
            if worker.exitcode != 0:
                raise RuntimeError(
                    f"Benchmark worker {fn.__name__} exited with code {worker.exitcode}."
                )
            return result
        finally:
            if worker.pid is not None and worker.is_alive():
                worker.terminate()
                worker.join(timeout=1)
                if worker.is_alive():
                    worker.kill()
                    worker.join()
            worker.close()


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


def _ort_session(model):
    import onnxruntime as ort

    session = ort.InferenceSession(str(model), providers=["CUDAExecutionProvider"])
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("ONNX Runtime could not initialize CUDAExecutionProvider.")
    return session


class _OrtRunner:
    """Runs ONNX Runtime CUDA with device-resident inputs and outputs."""

    def __init__(self, model, feeds, names):
        self.session = _ort_session(model)
        self.names = names
        self.binding = self.session.io_binding()
        self.set_inputs(feeds)

    def set_inputs(self, feeds, cache=None):
        import onnxruntime as ort

        self.binding.clear_binding_inputs()
        self.binding.clear_binding_outputs()
        self.values = []
        for name, value in (cache or {}).items():
            self.values.append((name, value))
            self.binding.bind_ortvalue_input(name, value)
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
        for name in self.names:
            self.binding.bind_output(name, "cuda", 0)

    def run(self):
        self.session.run_with_iobinding(self.binding)
        self.binding.synchronize_outputs()

    def device_outputs(self):
        return self.binding.get_outputs()

    def outputs(self):
        return (value.numpy() for value in self.device_outputs())


class _CudaRunner:
    """Runs onnx-light-cuda with every data tensor on the GPU."""

    def __init__(
        self, model, feeds, names, *, optimize=False, last_token_logits=False, retention_cap=0
    ):
        from onnx_light import onnx_lib
        from onnx_light.onnx_py._onnxpykernels import runtime

        import onnx_light_cuda as olc
        from onnx_light_cuda._device import _arena_statistics

        self.olc = olc
        self.arena_statistics = _arena_statistics
        self.names = names
        proto = onnx_lib.load(str(model), load_external_data=False)
        if optimize or last_token_logits:
            proto = olc.optimize_model_for_cuda(proto, last_token_logits=last_token_logits)
        opset = next(o.version for o in proto.opset_import if o.domain in ("", "ai.onnx"))
        self.context = olc.make_runtime_context(
            opset=opset, allow_host_tensors=True, retention_cap=retention_cap
        )
        self.context.release_intermediates = True
        olc.set_kernel_usage_recording(self.context, True)
        gather_indices = {
            node.input[1]
            for node in proto.graph.node
            if node.domain in ("", "ai.onnx")
            and node.op_type == "Gather"
            and len(node.input) == 2
        }
        for initializer in proto.graph.initializer:
            # Shape kernels (Reshape, Unsqueeze) read small INT64 control tensors on the host.
            if initializer.data_type == 7 and initializer.name not in gather_indices:
                tensor = runtime.tensor_from_proto(initializer)
            else:
                array = onnx_lib.numpy_helper.to_array(
                    initializer, base_dir=str(Path(model).resolve().parent)
                )
                tensor = olc.to_device(self.context, array, initializer.name)
            self.context.put(initializer.name, tensor, "initializer")
        self.set_inputs(feeds)
        self.session = runtime.RuntimeSession(proto)

    def set_inputs(self, feeds, cache=None):
        for name, value in (cache or {}).items():
            self.context.put(name, value, "input")
        for name, value in feeds.items():
            self.context.put(name, self.olc.to_device(self.context, value, name), "input")

    def dispatch(self):
        self.session.run(self.context)

    def run(self, verbose=0, label="onnx-light-cuda"):
        self.dispatch()
        if verbose >= 2:
            stats = self.arena_statistics(self.context)
            _progress(
                verbose,
                f"{label}: dispatch returned; synchronizing GPU "
                f"(arena peak: {stats['peak_allocated_size'] / 2**20:.1f} MiB live, "
                f"{stats['reserved_size'] / 2**20:.1f} MiB currently reserved)",
                level=2,
            )
        self.olc.synchronize()

    def device_outputs(self):
        return [self.context.get(name) for name in self.names]

    def outputs(self):
        return (self.olc.to_host(value) for value in self.device_outputs())

    def finish_kernel_check(self):
        names = sorted(set(self.olc.used_kernel_names(self.context)))
        cpu = [name for name in names if not name.startswith("onnx_light_cuda::")]
        if cpu:
            raise AssertionError(f"Unexpected CPU data kernels: {cpu}")
        self.olc.set_kernel_usage_recording(self.context, False)
        self.olc.clear_used_kernel_names(self.context)


def _prepare_inputs(model, directory, prompt_length, dtype, verbose=0):
    _progress(verbose, "Reference: initializing ONNX Runtime CUDA session")
    _progress(verbose, "ONNX Runtime: loading model and optimizing graph", level=2)
    session = _ort_session(model)
    inputs = {value.name: value for value in session.get_inputs()}
    output_metadata = {value.name: value for value in session.get_outputs()}
    if not set(REQUIRED_TOKEN_INPUTS).issubset(inputs) or "logits" not in output_metadata:
        raise ValueError("Expected input_ids, attention_mask and logits.")
    if any(inputs[name].type != "tensor(int64)" for name in REQUIRED_TOKEN_INPUTS):
        raise ValueError("Token and attention mask inputs must be INT64.")
    if POSITION_IDS_INPUT in inputs and inputs[POSITION_IDS_INPUT].type != "tensor(int64)":
        raise ValueError("position_ids must be INT64 when present.")
    has_position_ids = POSITION_IDS_INPUT in inputs
    source_type = "tensor(float)" if dtype == "float32" else "tensor(float16)"
    cache_dtype = _numpy_dtype(dtype)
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
        "attention_mask": np.ones((1, prompt_length), dtype=np.int64),
        **{name: np.empty(shape, dtype=cache_dtype) for name, shape in cache_shapes.items()},
    }
    if has_position_ids:
        prefill[POSITION_IDS_INPUT] = np.arange(prompt_length, dtype=np.int64)[None, :]
    _progress(
        verbose,
        f"Reference: running prefill ({prompt_length} prompt tokens, {len(layers)} KV layers)",
    )
    logits, *cache = expected = session.run(names, prefill)
    decode = {
        "input_ids": np.argmax(logits[:, -1:, :], axis=-1).astype(np.int64),
        "attention_mask": np.ones((1, prompt_length + 1), dtype=np.int64),
        **dict(zip(cache_outputs, cache, strict=True)),
    }
    if has_position_ids:
        decode[POSITION_IDS_INPUT] = np.array([[prompt_length]], dtype=np.int64)
    _progress(verbose, "Reference: running decode (1 token, using prefill KV caches)")
    decode_expected = session.run(names, decode)
    _progress(verbose, "Reference: saving inputs and expected outputs")
    for phase, feeds, outputs in (
        ("prefill", prefill, expected),
        ("decode", decode, decode_expected),
    ):
        np.savez(directory / f"{phase}-inputs.npz", **feeds)
        np.savez(directory / f"{phase}-expected.npz", **dict(zip(names, outputs, strict=True)))


def _validate_outputs(outputs, expected, label, dtype, allow_mismatch):
    rtol, atol = TOLERANCES[dtype]
    counts = {"logits": 0, "KV cache": 0}
    totals = {"logits": 0, "KV cache": 0}
    logit_error = 0.0
    same_token = False
    for name, result in zip(expected.files, outputs, strict=True):
        reference = expected[name]
        if result.shape != reference.shape or result.dtype != _numpy_dtype(dtype):
            raise AssertionError(
                f"{label} {name}: {result.shape}/{result.dtype} != {reference.shape}/{dtype}"
            )
        logits = name == "logits"
        group = "logits" if logits else "KV cache"
        totals[group] += result.size
        result_flat, reference_flat = result.reshape(-1), reference.reshape(-1)
        for start in range(0, result.size, VALIDATION_CHUNK_SIZE):
            chunk = slice(start, start + VALIDATION_CHUNK_SIZE)
            actual = result_flat[chunk].astype(np.float32, copy=False)
            target = reference_flat[chunk].astype(np.float32, copy=False)
            if allow_mismatch:
                close = np.isclose(actual, target, rtol=rtol, atol=atol, equal_nan=True)
                counts[group] += close.size - int(np.count_nonzero(close))
            else:
                np.testing.assert_allclose(
                    actual,
                    target,
                    rtol=rtol,
                    atol=atol,
                    err_msg=f"{label} {name} (offset {start})",
                )
            if logits:
                logit_error = np.maximum(logit_error, np.abs(actual - target).max())
        if logits:
            same_token = np.array_equal(
                result[:, -1].argmax(axis=-1), reference[:, -1].argmax(axis=-1)
            )
    mismatch = {"counts": counts, "totals": totals, "same_token": same_token}
    return float(logit_error), mismatch if any(counts.values()) else None


def _measure_backend(
    backend,
    model,
    directory,
    repeat,
    warmup,
    dtype,
    allow_mismatch=False,
    verbose=0,
    optimize_cuda=False,
    retention_cap=None,
):
    results = {}
    mismatches = {}
    for phase in ("prefill", "decode"):
        label = f"{backend} {phase}"
        _progress(verbose, f"{label}: loading inputs")
        with np.load(directory / f"{phase}-inputs.npz", allow_pickle=False) as archive:
            feeds = {name: archive[name] for name in archive.files}
        with np.load(directory / f"{phase}-expected.npz", allow_pickle=False) as expected:
            _progress(verbose, f"{label}: initializing session and binding inputs")
            started = perf_counter()
            try:
                if backend == "onnx-light-cuda":
                    runner = _CudaRunner(
                        model,
                        feeds,
                        expected.files,
                        optimize=optimize_cuda,
                        retention_cap=0 if retention_cap is None else retention_cap,
                    )
                else:
                    runner = _OrtRunner(model, feeds, expected.files)
                _progress(
                    verbose,
                    f"{label}: session ready in {perf_counter() - started:.2f} s",
                    level=2,
                )
                first_run = f"warmup 1/{warmup} and validation" if warmup else "validation"
                _progress(verbose, f"{label}: running forward pass for {first_run}")
                if isinstance(runner, _CudaRunner):
                    runner.run(verbose, label)
                else:
                    runner.run()
            except Exception as error:
                return {"unsupported": str(error).strip().splitlines()[0][:140]}
            if backend == "onnx-light-cuda":
                runner.finish_kernel_check()
            _progress(verbose, f"{label}: comparing logits and KV caches against the reference")
            results[f"{phase}_error"], mismatch = _validate_outputs(
                runner.outputs(), expected, label, dtype, allow_mismatch
            )
        if warmup:
            _progress(verbose, f"{label}: warmup 1/{warmup} complete", level=3)
        if mismatch is not None:
            mismatches[phase] = mismatch
        for index in range(1, warmup):
            runner.run()
            _progress(verbose, f"{label}: warmup {index + 1}/{warmup} complete", level=3)
        _progress(verbose, f"{label}: {repeat} timed runs")
        samples = []
        for index in range(repeat):
            started = perf_counter()
            runner.run()
            elapsed = perf_counter() - started
            samples.append(elapsed)
            _progress(
                verbose,
                f"{label}: run {index + 1}/{repeat} took {elapsed * 1000:.3f} ms",
                level=3,
            )
        results[phase] = float(np.median(samples)) * 1000
        if isinstance(runner, _CudaRunner) and retention_cap is not None:
            results[f"{phase}_arena"] = runner.arena_statistics(runner.context)
        _progress(verbose, f"{label}: median {results[phase]:.3f} ms")
        del runner
    if mismatches:
        results["mismatches"] = mismatches
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", type=Path, help="Local FP32 or FP16 ONNX LLM with past/present KV caches"
    )
    parser.add_argument("--prompt-length", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    _add_progress_options(parser)
    _add_cuda_optimization_option(parser)
    parser.add_argument(
        "--cuda-arena-retention-mib",
        type=int,
        help="Cap the native CUDA free-block cache in MiB (default: 0) and report arena memory",
    )
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Report numerical tolerance violations without skipping timing",
    )
    args = parser.parse_args(argv)
    if min(args.prompt_length, args.repeat) <= 0:
        parser.error("prompt length and repeat must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    retention_mib = args.cuda_arena_retention_mib
    if retention_mib is not None and retention_mib < 0:
        parser.error("--cuda-arena-retention-mib must be nonnegative")

    model = args.model.resolve(strict=True)
    _progress(args.verbose, f"Reading model {model}")
    dtype = _source_dtype(model)
    _progress(
        args.verbose,
        f"Precision: {dtype}; {args.prompt_length} prompt tokens, "
        f"{args.warmup} warmups and {args.repeat} timed runs",
    )
    with TemporaryDirectory(prefix="onnx-light-cuda-benchmark-model-") as workdir:
        directory = Path(workdir)
        # Preparation and each timed backend have separate processes and CUDA contexts.
        _progress(args.verbose, "Preparing ONNX Runtime CUDA reference")
        started = perf_counter()
        _run_in_worker(_prepare_inputs, model, directory, args.prompt_length, dtype, args.verbose)
        _progress(args.verbose, f"Reference ready in {perf_counter() - started:.2f} s")
        input_shapes = {}
        for phase in ("prefill", "decode"):
            with np.load(directory / f"{phase}-inputs.npz", allow_pickle=False) as archive:
                input_shapes[phase] = {name: archive[name].shape for name in archive.files}
        timings = {}
        for index, backend in enumerate(BACKENDS, 1):
            _progress(args.verbose, f"[{index}/{len(BACKENDS)}] Benchmarking {backend}")
            started = perf_counter()
            timings[backend] = _run_in_worker(
                _measure_backend,
                backend,
                model,
                directory,
                args.repeat,
                args.warmup,
                dtype,
                args.allow_mismatch,
                args.verbose,
                args.optimize_cuda,
                None if retention_mib is None else retention_mib * 2**20,
            )
            if "unsupported" in timings[backend]:
                _progress(
                    args.verbose,
                    f"{backend}: unsupported ({timings[backend]['unsupported']})",
                )
            else:
                _progress(args.verbose, f"{backend}: done in {perf_counter() - started:.2f} s")
    print(
        f"Batch 1, {args.prompt_length} prompt tokens, {dtype}, CUDA, "
        f"{args.warmup} warmups, {args.repeat} runs; median latency."
    )
    if args.optimize_cuda:
        print("onnx-light-cuda: CUDA graph optimizations enabled.")
    for phase, shapes in input_shapes.items():
        print(f"{phase} inputs:")
        for name, shape in list(shapes.items())[:5]:
            print(f"  {name:<24} {shape}")
        if len(shapes) > 5:
            print(f"  ... {len(shapes) - 5} more KV cache inputs")
    header = f"{'Backend':<16} {'Prefill (ms)':>12} {'Decode (ms)':>12}"
    print(f"{header} {'Max |dlogits| vs ORT':>26}")
    for backend, result in timings.items():
        if "unsupported" in result:
            print(f"{backend:<16} {'n/a':>12} {'n/a':>12}  ({result['unsupported']})")
            continue
        error = max(result["prefill_error"], result["decode_error"])
        print(f"{backend:<16} {result['prefill']:12.3f} {result['decode']:12.3f} {error:26.3g}")
    for backend, result in timings.items():
        if "unsupported" in result:
            continue
        for phase, mismatch in result.get("mismatches", {}).items():
            groups = ", ".join(
                f"{group}: {count}/{mismatch['totals'][group]}"
                for group, count in mismatch["counts"].items()
            )
            token = "matches" if mismatch["same_token"] else "differs"
            print(
                f"Validation warning: {backend} {phase} exceeds tolerance "
                f"({groups}); greedy next token {token}."
            )
    ort, cuda = (timings[backend] for backend in BACKENDS)
    if retention_mib is not None and "unsupported" not in cuda:
        print(f"onnx-light-cuda arena (free-block cap: {retention_mib} MiB):")
        for phase in ("prefill", "decode"):
            stats = cuda[f"{phase}_arena"]
            print(
                f"  {phase}: {stats['reserved_size']} bytes reserved after timing, "
                f"{stats['peak_allocated_size']} bytes peak live"
            )
    if "unsupported" in ort or "unsupported" in cuda:
        print("Speedup unavailable because one backend could not run this model.")
    else:
        print(
            f"Speedup (ORT / onnx-light-cuda): prefill {ort['prefill'] / cuda['prefill']:.3f}x, "
            f"decode {ort['decode'] / cuda['decode']:.3f}x"
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
