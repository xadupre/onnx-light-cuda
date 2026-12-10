# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Run Qwen3 prefill and cached decoding entirely on CUDA.

Example: ``python -m tools_ol_cuda.run_qwen /path/to/model.onnx --steps 2``.
Only shape/axes tensors remain on the host. No CPU data kernels are registered.
"""

import argparse
from pathlib import Path

import numpy as np
from onnx_light import onnx_lib
from onnx_light.onnx.helper import tensor_dtype_to_np_dtype
from onnx_light.onnx_py._onnxpykernels import runtime

import onnx_light_cuda as olc


def run(model_path, sequence_length=4, steps=2):
    if olc.device_count() == 0:
        raise RuntimeError("A CUDA device is required.")
    model = olc.optimize_model_for_cuda(onnx_lib.load(model_path, load_external_data=False))
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    context = olc.make_runtime_context(opset=opset, allow_host_tensors=True)
    olc.set_kernel_usage_recording(context, True)
    for initializer in model.graph.initializer:
        # The shared Reshape/Unsqueeze kernels read small INT64 control tensors.
        array = onnx_lib.numpy_helper.to_array(
            initializer, base_dir=str(Path(model_path).resolve().parent)
        )
        tensor = (
            runtime.tensor_from_proto(initializer)
            if initializer.data_type == 7
            else olc.to_device(context, array, initializer.name)
        )
        context.put(initializer.name, tensor, "initializer")
    session = runtime.RuntimeSession(model)
    for value in model.graph.input:
        if value.name.startswith("past_key_values."):
            dims = value.type.tensor_type.shape.dim
            dtype = tensor_dtype_to_np_dtype(value.type.tensor_type.elem_type)
            array = np.empty((1, dims[1].dim_value, 0, dims[3].dim_value), dtype=dtype)
            context.put(value.name, olc.to_device(context, array, value.name), "input")
    past = 0
    tokens = np.arange(1, sequence_length + 1, dtype=np.int64)[None, :]
    for step in range(steps):
        length = tokens.shape[1]
        feeds = {
            "input_ids": tokens,
            "position_ids": np.arange(past, past + length, dtype=np.int64)[None, :],
            "attention_mask": np.ones((1, past + length), dtype=np.int64),
        }
        for name, array in feeds.items():
            context.put(name, olc.to_device(context, array, name), "input")
        session.run(context)
        for value in model.graph.output:
            if context.get(value.name).device != "GPU0":
                raise AssertionError(f"{value.name} did not stay on CUDA.")
        logits = olc.to_host(context.get("logits"))
        if not np.isfinite(logits).all():
            raise AssertionError("Non-finite Qwen logits.")
        tokens = np.argmax(logits[:, -1:], axis=-1).astype(np.int64)
        print(f"step={step} logits={logits.shape} next_token={tokens.item()} device=GPU0")
        for value in model.graph.input:
            if value.name.startswith("past_key_values."):
                present = value.name.replace("past_key_values.", "present.")
                context.put(value.name, context.get(present), "input")
        past += length
    names = sorted(set(olc.used_kernel_names(context)))
    if not all(name.startswith("onnx_light_cuda::") for name in names):
        raise AssertionError(f"Unexpected CPU data kernel: {names}")
    print("CUDA kernels:", ", ".join(names))
    return logits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--sequence-length", type=int, default=4)
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    if args.sequence_length < 1 or args.steps < 1:
        parser.error("--sequence-length and --steps must be positive.")
    run(args.model, args.sequence_length, args.steps)
