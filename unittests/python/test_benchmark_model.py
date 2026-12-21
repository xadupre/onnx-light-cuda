import os
import selectors
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import numpy as np
import pytest
from onnx_light.onnx import TensorProto, helper, numpy_helper, save

import onnx_light_cuda as olc
from onnx_light_cuda._device import _arena_statistics
from tools_ol_cuda.benchmark_model import (
    VALIDATION_CHUNK_SIZE,
    _CudaRunner,
    _run_in_worker,
    _validate_outputs,
    main,
)


def _hold_worker():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    print(os.getpid(), flush=True)
    time.sleep(60)


@pytest.mark.skipif(os.name != "posix", reason="Uses POSIX signals and pipe readiness")
def test_interrupt_reaps_running_worker():
    script = """\
from tools_ol_cuda.benchmark_model import _run_in_worker
from unittests.python.test_benchmark_model import _hold_worker
try:
    _run_in_worker(_hold_worker)
except KeyboardInterrupt:
    raise SystemExit(130) from None
"""
    worker_pid = None
    with subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            assert process.stdout is not None
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                assert selector.select(timeout=15), "Worker did not start"
            worker_pid = int(process.stdout.readline())
            process.send_signal(signal.SIGINT)
            _, stderr = process.communicate(timeout=10)
            assert process.returncode == 130, stderr
            with pytest.raises(ProcessLookupError):
                os.kill(worker_pid, 0)
            worker_pid = None
        finally:
            if process.poll() is None:
                process.kill()
            if worker_pid is not None:
                with suppress(ProcessLookupError):
                    os.kill(worker_pid, signal.SIGKILL)


def test_worker_reports_abnormal_exit():
    with pytest.raises(RuntimeError, match="exited with code 7 without returning a result"):
        _run_in_worker(os._exit, 7)


def test_validation_counts_mismatches_across_chunks(tmp_path):
    logits = np.zeros((1, 2, VALIDATION_CHUNK_SIZE), dtype=np.float16)
    actual = logits.copy()
    actual[0, 0, 0] = 1
    actual[0, 1, -1] = 2
    cache = np.zeros(2, dtype=np.float16)
    path = tmp_path / "expected.npz"
    np.savez(path, logits=logits, cache=cache)
    with np.load(path, allow_pickle=False) as expected:
        error, mismatch = _validate_outputs([actual, cache], expected, "prefill", "float16", True)
        assert error == 2
        assert mismatch == {
            "counts": {"logits": 2, "KV cache": 0},
            "totals": {"logits": logits.size, "KV cache": cache.size},
            "same_token": False,
        }
        actual[0, 0, 0] = 0
        with pytest.raises(AssertionError, match=f"logits \\(offset {VALIDATION_CHUNK_SIZE}\\)"):
            _validate_outputs([actual, cache], expected, "prefill", "float16", False)


@pytest.mark.skipif(olc.device_count() == 0, reason="No CUDA device available")
def test_cuda_runner_releases_intermediates(local_model):
    model = local_model("float32")
    keys = ("past_key_values.0.key", "past_key_values.0.value")
    names = ["logits", "present.0.key", "present.0.value"]
    feeds = {
        "input_ids": np.array([[1, 2, 3]], dtype=np.int64),
        "attention_mask": np.ones((1, 3), dtype=np.int64),
        "position_ids": np.array([[0, 1, 2]], dtype=np.int64),
        **{name: np.empty((1, 1, 0, 4), dtype=np.float32) for name in keys},
    }
    runner = _CudaRunner(model, feeds, names)
    for _ in range(2):
        runner.run()
        assert not runner.context.has("hidden")
        stats = _arena_statistics(runner.context)
        assert stats["reserved_size"] == stats["total_allocated_size"]
    logits, key, value = runner.device_outputs()
    assert tuple(logits.shape) == (1, 3, 4)
    assert tuple(key.shape) == tuple(value.shape) == (1, 1, 3, 4)


@pytest.fixture
def local_model(tmp_path):
    def make(dtype, with_position_ids=True, transpose_head=False):
        elem_type = TensorProto.FLOAT16 if dtype == "float16" else TensorProto.FLOAT
        weights = np.arange(64, dtype=np.float32).reshape(16, 4) / 64
        weights[:, -1] += 1
        token_inputs = [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "seq"]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [1, "total"]),
        ]
        if with_position_ids:
            token_inputs.insert(
                1, helper.make_tensor_value_info("position_ids", TensorProto.INT64, [1, "seq"])
            )
        graph = helper.make_graph(
            [
                helper.make_node("Gather", ["weights", "input_ids"], ["hidden"]),
                helper.make_node(
                    "Attention",
                    [
                        "hidden",
                        "hidden",
                        "hidden",
                        "",
                        "past_key_values.0.key",
                        "past_key_values.0.value",
                    ],
                    [
                        "attention_output" if transpose_head else "logits",
                        "present.0.key",
                        "present.0.value",
                    ],
                    q_num_heads=1,
                    kv_num_heads=1,
                    is_causal=1,
                ),
            ],
            "cached_decoder",
            [
                *token_inputs,
                *[
                    helper.make_tensor_value_info(
                        f"past_key_values.0.{kind}", elem_type, [1, 1, "past", 4]
                    )
                    for kind in ("key", "value")
                ],
            ],
            [
                helper.make_tensor_value_info("logits", elem_type, [1, "seq", 4]),
                *[
                    helper.make_tensor_value_info(
                        f"present.0.{kind}", elem_type, [1, 1, "total", 4]
                    )
                    for kind in ("key", "value")
                ],
            ],
            [numpy_helper.from_array(weights.astype(dtype), name="weights")],
        )
        if transpose_head:
            head = np.arange(16, dtype=np.float32).reshape(4, 4) / 16
            graph.initializer.append(numpy_helper.from_array(head.astype(dtype), name="head"))
            graph.node.extend(
                [
                    helper.make_node("Transpose", ["head"], ["transposed_head"], perm=[1, 0]),
                    helper.make_node(
                        "MatMul", ["attention_output", "transposed_head"], ["logits"]
                    ),
                ]
            )
        path = tmp_path / "model.onnx"
        save(
            helper.make_model(graph, opset_imports=[helper.make_opsetid("", 24)], ir_version=10),
            str(path),
            save_as_external_data=True,
            location="weights.bin",
            size_threshold=0,
        )
        return path

    return make


@pytest.fixture
def run_benchmark():
    if olc.device_count() == 0:
        pytest.skip("No CUDA device available.")
    ort = pytest.importorskip("onnxruntime")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("ONNX Runtime CUDA provider is unavailable.")

    def run(module, model, *args):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                f"tools_ol_cuda.{module}",
                str(model),
                "--prompt-length",
                "3",
                "--warmup",
                "1",
                "--repeat",
                "1",
                *args,
            ],
            check=False,
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[2],
            timeout=90,
        )
        assert result.returncode == 0, result.stderr
        return result

    return run


def test_progress_options_conflict(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["unused.onnx", "-v", "--quiet"])
    assert exc.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


@pytest.mark.parametrize("flags", [(), ("-v",), ("-vv",), ("--quiet",)])
def test_forward_cli_progress(local_model, run_benchmark, flags):
    model = local_model("float16" if flags == ("-v",) else "float32")
    result = run_benchmark("benchmark_model", model, *flags)
    assert "Speedup (ORT / onnx-light-cuda)" in result.stdout
    assert "[benchmark_model]" not in result.stdout
    assert ("[benchmark_model]" in result.stderr) == (flags != ("--quiet",))
    assert ("session ready" in result.stderr) == (flags in (("-v",), ("-vv",)))
    assert ("run 1/1 took" in result.stderr) == (flags == ("-vv",))
    if not flags:
        assert "Reference: running decode" in result.stderr
        assert "[2/2] Benchmarking onnx-light-cuda" in result.stderr
        for phase in ("prefill", "decode"):
            label = f"onnx-light-cuda {phase}:"
            assert f"{label} running forward pass for warmup 1/1 and validation" in result.stderr
            assert f"{label} comparing logits and KV caches" in result.stderr


def test_forward_rejects_dtype(capsys):
    with pytest.raises(SystemExit):
        main(["unused.onnx", "--dtype", "float16"])
    assert "unrecognized arguments: --dtype float16" in capsys.readouterr().err


def test_forward_rejects_negative_retention(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["unused.onnx", "--cuda-arena-retention-mib", "-1"])
    assert exc.value.code == 2
    assert "--cuda-arena-retention-mib must be nonnegative" in capsys.readouterr().err


def test_forward_reports_retention_comparison(local_model, run_benchmark):
    model = local_model("float32")
    reserved = []
    for cap in ("0", "1"):
        result = run_benchmark(
            "benchmark_model", model, "--quiet", "--cuda-arena-retention-mib", cap
        )
        assert "Speedup (ORT / onnx-light-cuda)" in result.stdout
        assert f"onnx-light-cuda arena (free-block cap: {cap} MiB):" in result.stdout
        (decode,) = [line for line in result.stdout.splitlines() if line.startswith("  decode: ")]
        reserved.append(int(decode.split()[1]))
        assert "bytes peak live" in decode
    assert reserved[1] > reserved[0]


def test_forward_without_position_ids(local_model, run_benchmark):
    model = local_model("float16", with_position_ids=False)
    result = run_benchmark("benchmark_model", model, "--quiet", "--warmup", "0")
    assert "Speedup (ORT / onnx-light-cuda)" in result.stdout
    assert "0 warmups" in result.stdout


@pytest.mark.skipif(olc.device_count() == 0, reason="No CUDA device available.")
def test_cuda_runner_fuses_weight_transpose_only_when_requested(local_model):
    model = local_model("float32", transpose_head=True)
    original = {path.name: path.read_bytes() for path in model.parent.iterdir()}
    feeds = {
        "input_ids": np.array([[1, 2, 3]], dtype=np.int64),
        "attention_mask": np.ones((1, 3), dtype=np.int64),
        "position_ids": np.array([[0, 1, 2]], dtype=np.int64),
        "past_key_values.0.key": np.empty((1, 1, 0, 4), dtype=np.float32),
        "past_key_values.0.value": np.empty((1, 1, 0, 4), dtype=np.float32),
    }
    results = []
    for optimize, last_token in ((False, False), (True, False), (True, True)):
        runner = _CudaRunner(
            model,
            feeds,
            ["logits", "present.0.key", "present.0.value"],
            optimize=optimize,
            last_token_logits=last_token,
        )
        runner.run()
        names = runner.olc.used_kernel_names(runner.context)
        assert ("onnx_light_cuda::MatMulTransposedB" in names) == optimize
        assert ("onnx_light_cuda::Transpose" in names) != optimize
        results.append(tuple(runner.outputs()))
    raw, fused, last = results
    for original_output, fused_output in zip(raw, fused, strict=True):
        np.testing.assert_allclose(original_output, fused_output, rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(last[0], fused[0][:, -1:, :], rtol=3e-5, atol=3e-5)
    for original_cache, last_cache in zip(fused[1:], last[1:], strict=True):
        np.testing.assert_array_equal(original_cache, last_cache)
    assert {path.name: path.read_bytes() for path in model.parent.iterdir()} == original
