import pytest

from tools_ol_cuda.benchmark_model_generate import main

pytest_plugins = ("unittests.python.test_benchmark_model",)


def test_generation_rejects_dtype(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["unused.onnx", "--dtype", "float16"])
    assert exc.value.code == 2
    assert "unrecognized arguments: --dtype float16" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("dtype", "flags"), [("float32", ()), ("float16", ("-vv",)), ("float32", ("--quiet",))]
)
def test_generation_uses_local_model_at_native_precision(
    local_model, run_benchmark, dtype, flags
):
    model = local_model(dtype)
    original = {path.name: path.read_bytes() for path in model.parent.iterdir()}
    result = run_benchmark("benchmark_model_generate", model, "--new-tokens", "3", *flags)
    assert "3 greedy tokens" in result.stdout
    assert "Prefill (ms)" in result.stdout
    assert "Speedup (ORT / onnx-light-cuda)" in result.stdout
    assert "generated tokens differ" not in result.stdout
    assert "[benchmark_model_generate]" not in result.stdout
    assert ("[2/2] Benchmarking onnx-light-cuda" in result.stderr) == (flags != ("--quiet",))
    assert ("run 1/1 took" in result.stderr) == (flags == ("-vv",))
    assert {path.name: path.read_bytes() for path in model.parent.iterdir()} == original


def test_generation_without_position_ids(local_model, run_benchmark):
    model = local_model("float32", with_position_ids=False)
    result = run_benchmark(
        "benchmark_model_generate", model, "--new-tokens", "3", "--warmup", "0", "--quiet"
    )
    assert "Speedup (ORT / onnx-light-cuda)" in result.stdout
    assert "0 warmups" in result.stdout


def test_generation_with_last_token_logits(local_model, run_benchmark):
    model = local_model("float32", transpose_head=True)
    result = run_benchmark(
        "benchmark_model_generate",
        model,
        "--new-tokens",
        "3",
        "--optimize-cuda",
        "--last-token-logits",
        "--cuda-arena-retention-mib",
        "1",
    )
    assert "last-token logits only" in result.stdout
    assert "free-block cache limit 1 MiB" in result.stdout
    assert "generated tokens differ" not in result.stdout
