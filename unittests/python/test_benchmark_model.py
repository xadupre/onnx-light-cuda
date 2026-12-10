import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from onnx_light.onnx import TensorProto, helper, numpy_helper, save

import onnx_light_cuda as olc
from tools_ol_cuda.benchmark_model import main


@pytest.fixture
def local_model(tmp_path):
    def make(dtype, with_position_ids=True):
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
                    ["logits", "present.0.key", "present.0.value"],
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


def test_forward_rejects_dtype(capsys):
    with pytest.raises(SystemExit):
        main(["unused.onnx", "--dtype", "float16"])
    assert "unrecognized arguments: --dtype float16" in capsys.readouterr().err


def test_forward_without_position_ids(local_model, run_benchmark):
    model = local_model("float16", with_position_ids=False)
    result = run_benchmark("benchmark_model", model, "--quiet")
    assert "Speedup (ORT / onnx-light-cuda)" in result.stdout
