#!/usr/bin/env python3
"""Compare greedy generation on two CUDA runtimes using a local ONNX model.

The model is used at its native precision. Each runtime keeps its
own KV caches on CUDA and uses the same seed prompt. Timings include input
binding and greedy token selection; only logits are read back to the host.
Pass ``--optimize-cuda`` to optimize an in-memory copy of the graph
for onnx-light-cuda only.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from tools_ol_cuda.benchmark_model import (
    BACKENDS,
    CACHE_INPUT,
    FLOAT_TYPES,
    POSITION_IDS_INPUT,
    REQUIRED_TOKEN_INPUTS,
    TOKEN_INPUTS,
    _add_cuda_optimization_option,
    _add_progress_options,
    _CudaRunner,
    _numpy_dtype,
    _OrtRunner,
    _progress,
    _run_in_worker,
)

_log = partial(_progress, name="benchmark_model_generate")


def _model_info(model):
    from onnx_light.onnx import TensorProto, load

    graph = load(str(model), load_external_data=False).graph
    inputs = {value.name: value.type.tensor_type for value in graph.input}
    outputs = {value.name: value.type.tensor_type for value in graph.output}
    if not set(REQUIRED_TOKEN_INPUTS).issubset(inputs) or "logits" not in outputs:
        raise ValueError("Expected input_ids, attention_mask and logits.")
    if any(inputs[name].elem_type != TensorProto.INT64 for name in REQUIRED_TOKEN_INPUTS):
        raise ValueError("Token and attention mask inputs must be INT64.")
    if POSITION_IDS_INPUT in inputs and inputs[POSITION_IDS_INPUT].elem_type != TensorProto.INT64:
        raise ValueError("position_ids must be INT64 when present.")
    has_position_ids = POSITION_IDS_INPUT in inputs
    logits = outputs["logits"]
    if logits.elem_type not in (FLOAT_TYPES["float32"], FLOAT_TYPES["float16"]):
        raise ValueError("The logits output must be FLOAT or FLOAT16.")
    if len(logits.shape.dim) != 3 or (vocab_size := logits.shape.dim[-1].dim_value) <= 0:
        raise ValueError(
            "logits must have shape [batch, sequence, vocabulary] with static vocabulary."
        )

    cache = {}
    layers = {}
    for name, metadata in inputs.items():
        if name in TOKEN_INPUTS:
            continue
        match = CACHE_INPUT.fullmatch(name)
        if match is None:
            raise ValueError(f"Unsupported model input: {name}")
        layer, kind = match.groups()
        present = f"present.{layer}.{kind}"
        dtype = next(
            (name for name, code in FLOAT_TYPES.items() if code == metadata.elem_type), None
        )
        dims = metadata.shape.dim
        if (
            dtype is None
            or len(dims) != 4
            or any(dims[i].dim_value <= 0 for i in (1, 3))
            or present not in outputs
            or outputs[present].elem_type != metadata.elem_type
        ):
            raise ValueError(f"Invalid cache input {name} or matching output {present}.")
        cache[name] = (present, (1, dims[1].dim_value, 0, dims[3].dim_value), dtype)
        layers.setdefault(layer, set()).add(kind)
    if not layers or any(kinds != {"key", "value"} for kinds in layers.values()):
        raise ValueError("Expected past key and value inputs for every cache layer.")
    return vocab_size, cache, has_position_ids


def _generate(runner, read_logits, prompt, empty_cache, new_tokens, has_position_ids):
    # The CUDA logits copy already waits for inference on the legacy default stream.
    run = runner.dispatch if isinstance(runner, _CudaRunner) else runner.run
    generated = []
    elapsed = []
    tokens = prompt
    past = 0
    device_cache = {}
    for _ in range(new_tokens):
        started = perf_counter()
        length = tokens.shape[1]
        feeds = {
            "input_ids": tokens,
            "attention_mask": np.ones((1, past + length), dtype=np.int64),
        }
        if has_position_ids:
            feeds[POSITION_IDS_INPUT] = np.arange(past, past + length, dtype=np.int64)[None, :]
        if past == 0:
            feeds.update(empty_cache)
        runner.set_inputs(feeds, device_cache)
        run()
        logits, *values = runner.device_outputs()
        logits = read_logits(logits)
        if not np.isfinite(logits[:, -1]).all():
            raise ValueError("Non-finite logits while selecting the next token.")
        tokens = np.argmax(logits[:, -1:], axis=-1).astype(np.int64)
        generated.append(tokens.item())
        device_cache = dict(zip(empty_cache, values, strict=True))
        elapsed.append(perf_counter() - started)
        past += length
    return generated, elapsed[0] * 1000, float(np.mean(elapsed[1:])) * 1000


def _measure_backend(
    backend,
    model,
    cache,
    prompt,
    new_tokens,
    warmup,
    repeat,
    verbose,
    has_position_ids,
    optimize_cuda=False,
    last_token_logits=False,
    cuda_arena_retention_mib=0,
):
    _log(verbose, f"{backend}: initializing session and loading weights", level=2)
    names = ["logits", *(present for present, _, _ in cache.values())]
    empty_cache = {
        name: np.empty(shape, dtype=_numpy_dtype(dtype))
        for name, (_, shape, dtype) in cache.items()
    }
    if backend == "onnxruntime":
        from onnxruntime import OrtValue

        runner = _OrtRunner(model, {}, names)
        read_logits = OrtValue.numpy
    else:
        runner = _CudaRunner(
            model,
            {},
            names,
            optimize=optimize_cuda,
            last_token_logits=last_token_logits,
            retention_cap=cuda_arena_retention_mib * 2**20,
        )
        read_logits = runner.olc.to_host

    if warmup:
        _log(verbose, f"{backend}: {warmup} warmup runs")
    for index in range(warmup):
        _generate(runner, read_logits, prompt, empty_cache, new_tokens, has_position_ids)
        _log(verbose, f"{backend}: warmup {index + 1}/{warmup} complete", level=3)
    if warmup and backend == "onnx-light-cuda":
        runner.finish_kernel_check()

    _log(verbose, f"{backend}: {repeat} timed runs")
    samples = []
    for index in range(repeat):
        tokens, prefill, decode = _generate(
            runner, read_logits, prompt, empty_cache, new_tokens, has_position_ids
        )
        if not warmup and index == 0 and backend == "onnx-light-cuda":
            runner.finish_kernel_check()
        samples.append((prefill, decode))
        _log(
            verbose,
            f"{backend}: run {index + 1}/{repeat} took {prefill:.3f} ms prefill, "
            f"{decode:.3f} ms per decode token",
            level=3,
        )
    prefill, decode = np.median(samples, axis=0)
    _log(verbose, f"{backend}: median {prefill:.3f} ms prefill, {decode:.3f} ms per decode token")
    return tokens, prefill, decode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local ONNX LLM with past/present KV caches")
    parser.add_argument("--prompt-length", type=int, default=256)
    parser.add_argument("--new-tokens", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=10)
    _add_progress_options(parser)
    _add_cuda_optimization_option(parser)
    parser.add_argument(
        "--last-token-logits",
        action="store_true",
        help="Compute only the last token's logits on CUDA (requires --optimize-cuda)",
    )
    parser.add_argument(
        "--cuda-arena-retention-mib",
        type=int,
        default=0,
        help="Free-block cache limit in MiB for onnx-light-cuda (default: 0)",
    )
    args = parser.parse_args(argv)
    if min(args.prompt_length, args.repeat) <= 0:
        parser.error("prompt length and repeat must be positive")
    if args.new_tokens < 2:
        parser.error("--new-tokens must be at least 2 to measure decode")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if args.last_token_logits and not args.optimize_cuda:
        parser.error("--last-token-logits requires --optimize-cuda")
    if args.cuda_arena_retention_mib < 0:
        parser.error("--cuda-arena-retention-mib must be nonnegative")

    model = args.model.resolve(strict=True)
    _log(args.verbose, f"Reading model {model}")
    vocab_size, cache, has_position_ids = _model_info(model)
    prompt = np.random.default_rng(42).integers(
        0, vocab_size, size=(1, args.prompt_length), dtype=np.int64
    )
    timings = {}
    for index, backend in enumerate(BACKENDS, 1):
        _log(args.verbose, f"[{index}/{len(BACKENDS)}] Benchmarking {backend}")
        timings[backend] = _run_in_worker(
            _measure_backend,
            backend,
            model,
            cache,
            prompt,
            args.new_tokens,
            args.warmup,
            args.repeat,
            args.verbose,
            has_position_ids,
            args.optimize_cuda,
            args.last_token_logits,
            args.cuda_arena_retention_mib,
        )
    print(
        f"Batch 1, {args.prompt_length} prompt tokens, {args.new_tokens} greedy tokens, CUDA, "
        f"{args.warmup} warmups, {args.repeat} runs; median latency "
        "(prefill includes the first token, decode is per following token)."
    )
    if args.optimize_cuda:
        print("onnx-light-cuda: CUDA graph optimizations enabled.")
    if args.last_token_logits:
        print("onnx-light-cuda: last-token logits only; ONNX Runtime computes all logits.")
    if args.cuda_arena_retention_mib:
        print(f"onnx-light-cuda: free-block cache limit {args.cuda_arena_retention_mib} MiB.")
    print(f"{'Backend':<16} {'Prefill (ms)':>12} {'Decode (ms)':>12}")
    for backend, (_, prefill, decode) in timings.items():
        print(f"{backend:<16} {prefill:12.3f} {decode:12.3f}")
    ort_tokens, ort_prefill, ort_decode = timings["onnxruntime"]
    cuda_tokens, cuda_prefill, cuda_decode = timings["onnx-light-cuda"]
    if ort_tokens != cuda_tokens:
        print(
            f"Validation warning: generated tokens differ: ORT {ort_tokens}, CUDA {cuda_tokens}."
        )
    print(
        f"Speedup (ORT / onnx-light-cuda): prefill {ort_prefill / cuda_prefill:.3f}x, "
        f"decode {ort_decode / cuda_decode:.3f}x"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
