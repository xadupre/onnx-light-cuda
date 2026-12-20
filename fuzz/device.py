# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Bounded differential fuzzing of registered CUDA kernels against onnx-light CPU."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from onnx_light.onnx.helper import np_dtype_to_tensor_dtype
from onnx_light.onnx_lib import TensorProto, helper, numpy_helper
from onnx_light.onnx_py._onnxpykernels import runtime

import onnx_light_cuda as cuda

OPSET = 29
FLOAT_BINARY = {
    "Add",
    "Div",
    "Equal",
    "GeGLU",
    "Greater",
    "GreaterOrEqual",
    "Less",
    "LessOrEqual",
    "Mod",
    "Mul",
    "Pow",
    "PRelu",
    "Sub",
    "SwiGLU",
}
BOOL_BINARY = {"And", "Or", "Xor"}
BITWISE = {"BitShift", "BitwiseAnd", "BitwiseOr", "BitwiseXor"}
UNARY = {"Cos", "Neg", "Sigmoid", "Sin", "Sqrt"}
EXACT = {
    "Abs",
    "Cast",
    "Concat",
    "Expand",
    "Gather",
    "Neg",
    "Range",
    "Slice",
    "Tile",
    "Transpose",
    "Where",
}
TOLERANCE = {"Attention": 1e-4, "GeGLU": 5e-5, "MatMul": 5e-5, "MatMulTransposedB": 5e-5}


def generate(op, domain, rng):
    """Return ordered data inputs, CPU controls, and attributes for one valid node."""
    m, n, k = (int(value) for value in rng.integers(1, 9, size=3))
    empty = int(rng.integers(0, 4)) == 0

    def floats(*shape):
        return rng.uniform(-2, 2, size=shape).astype(np.float32)

    def ints(value):
        return np.asarray(value, dtype=np.int64)

    shape = (0 if empty else m, n)
    x = floats(*shape)
    if op == "Abs":
        dtype = rng.choice([np.float16, np.float32, np.float64, np.int8, np.int64])
        if np.issubdtype(dtype, np.integer):
            return [rng.integers(-64, 64, shape, dtype=dtype)], {}, {}
        return [x.astype(dtype)], {}, {}
    if op in UNARY:
        return [np.abs(x) if op == "Sqrt" else x], {}, {}
    if op in FLOAT_BINARY | BOOL_BINARY | BITWISE:
        rhs_shape = (n,) if rng.integers(2) else (shape[0], 1)
        if op in {"GeGLU", "SwiGLU"} and not domain:
            rhs_shape = shape
        y = floats(*rhs_shape)
        attrs = {}
        if op in BOOL_BINARY:
            x, y = x > 0, y > 0
        elif op in BITWISE:
            x, y = (
                rng.integers(0, 128, shape, dtype=np.uint32),
                rng.integers(0, 32, rhs_shape, dtype=np.uint32),
            )
            if op == "BitShift":
                attrs["direction"] = str(rng.choice(["LEFT", "RIGHT"]))
        elif op == "Pow":
            x = np.abs(x) + np.float32(0.25)
        elif op in {"Div", "Mod"}:
            y = np.abs(y) + np.float32(0.25)
            if op == "Mod":
                attrs["fmod"] = 1
        elif op == "GeGLU":
            attrs["approximate"] = str(rng.choice(["none", "tanh"]))
        elif op == "SwiGLU":
            attrs["alpha"] = float(rng.choice([0.5, 1, 1.5]))
        return [x, y], {}, attrs

    axis = int(rng.choice([-2, -1, 0, 1]))
    if op == "Cast":
        data = rng.integers(-2, 3, size=shape, dtype=np.int64)
        return [data], {}, {"to": int(rng.choice([TensorProto.BOOL, TensorProto.FLOAT]))}
    if op == "Concat":
        other = list(shape)
        other[axis] = k
        return [x, floats(*other)], {}, {"axis": axis}
    if op == "Expand":
        return [x[:1]], {1: ints([m, n])} if not empty else {1: ints([0, n])}, {}
    if op == "Gather":
        axis = -1 if empty else axis
        ids = rng.integers(-shape[axis], shape[axis], (k,), dtype=np.int64)
        return [x, ids], {}, {"axis": axis}
    if op in {"MatMul", "MatMulTransposedB"}:
        if op == "MatMul":
            return [floats(k, m, n), floats(n, m)], {}, {}
        return [floats(k, m, n), floats(m, n)], {}, {}
    if op == "Range":
        start, limit = rng.integers(-12, 13, size=2)
        return [], {0: ints(start), 1: ints(limit), 2: ints(rng.choice([-3, -1, 1, 3]))}, {}
    if op == "ReduceMean":
        return [floats(m, n)], {1: ints([axis])}, {"keepdims": int(rng.integers(2))}
    if op == "Softmax":
        return [floats(m, n)], {}, {"axis": axis}
    if op == "Slice":
        step = int(rng.choice([-2, -1, 1, 2]))
        start, stop = (-1, -n - 1) if step < 0 else (0, n)
        return [x], {1: ints([start]), 2: ints([stop]), 3: ints([-1]), 4: ints([step])}, {}
    if op == "Tile":
        return [x], {1: rng.integers(0, 4, size=2, dtype=np.int64)}, {}
    if op == "Transpose":
        if rng.integers(2):
            # Cover full and partial shared-memory tiles with an actual axis swap.
            rows, cols = (int(value) for value in rng.choice([31, 32, 33, 65], size=2))
            return [floats(0 if empty else rows, cols)], {}, {"perm": [1, 0]}
        return [floats(k, *shape)], {}, {"perm": rng.permutation(3).tolist()}
    if op == "Where":
        return [floats(shape[0], 1) > 0, x, floats(n)], {}, {}
    if op == "Attention":
        q = floats(m, 2, k, 2 * n)
        return (
            [q, floats(m, 1, k, 2 * n), floats(m, 1, k, n)],
            {},
            {"is_causal": int(rng.integers(2))},
        )
    if op == "RotaryEmbedding":
        return (
            [floats(m, k, 2 * n), floats(m, k, n), floats(m, k, n)],
            {},
            {
                "num_heads": 1,
                "interleaved": int(rng.integers(2)),
            },
        )
    if op == "HalfRotaryEmbedding":
        return [floats(m, k, 2 * n), floats(m, 1, 2 * n), floats(1, k, 2 * n)], {}, {}
    if op in {"RMSNormalization", "SkipSimplifiedLayerNormalization"}:
        data = [floats(m, k, n), floats(n)]
        if op == "SkipSimplifiedLayerNormalization":
            data.insert(1, floats(m, k, n))
        return data, {}, {"epsilon": float(rng.choice([1e-6, 1e-5, 1e-4]))}
    raise ValueError(f"No generator for {domain}:{op}")


def cpu_nodes(op, domain, names, attrs, arrays):
    """Lower CUDA-only operators to equivalent onnx-light CPU kernels."""
    if op == "MatMulTransposedB":
        return [
            helper.make_node("Transpose", [names[1]], ["weight_t"]),
            helper.make_node("MatMul", [names[0], "weight_t"], ["y"]),
        ]
    if op == "SkipSimplifiedLayerNormalization":
        return [
            helper.make_node("Add", names[:2], ["sum"]),
            helper.make_node("RMSNormalization", ["sum", names[2]], ["y"], **attrs),
        ]
    if op == "HalfRotaryEmbedding":
        half = arrays[0].shape[-1] // 2
        splits = numpy_helper.from_array(np.array([half, half], dtype=np.int64), "splits")
        return [
            helper.make_node("Constant", [], ["splits"], value=splits),
            helper.make_node("Split", [names[0], "splits"], ["a", "b"], axis=-1),
            helper.make_node("Neg", ["b"], ["minus_b"]),
            helper.make_node("Concat", ["minus_b", "a"], ["rotated"], axis=-1),
            helper.make_node("Mul", [names[0], names[1]], ["xc"]),
            helper.make_node("Mul", ["rotated", names[2]], ["rs"]),
            helper.make_node("Add", ["xc", "rs"], ["y"]),
        ]
    if op == "SwiGLU" and domain:
        alpha = numpy_helper.from_array(np.array(attrs["alpha"], dtype=np.float32), "alpha")
        return [
            helper.make_node("Constant", [], ["alpha"], value=alpha),
            helper.make_node("Mul", [names[0], "alpha"], ["scaled"]),
            helper.make_node("Sigmoid", ["scaled"], ["gate"]),
            helper.make_node("Mul", [names[0], "gate"], ["swish"]),
            helper.make_node("Mul", ["swish", names[1]], ["y"]),
        ]
    return [helper.make_node(op, names, ["y"], **attrs)]


def run(nodes, arrays, controls, *, gpu, domain=""):
    names = [f"x{i}" for i in range(len(arrays))]
    inputs = [
        helper.make_tensor_value_info(name, np_dtype_to_tensor_dtype(array.dtype), array.shape)
        for name, array in zip(names, arrays, strict=True)
    ]
    graph = helper.make_graph(
        nodes, "device_fuzz", inputs, [helper.make_empty_tensor_value_info("y")]
    )
    opsets = [helper.make_opsetid("", OPSET)]
    if domain:
        opsets.append(helper.make_opsetid(domain, 1))
    session = runtime.RuntimeSession(helper.make_model(graph, opset_imports=opsets))
    if gpu:
        context = cuda.make_runtime_context(opset=OPSET, allow_host_tensors=True)
        cuda.set_kernel_usage_recording(context, True)
    else:
        context = runtime.RuntimeContext(runtime.KernelContext(runtime.default_opset(OPSET)))
    for i, (name, array) in enumerate(zip(names, arrays, strict=True)):
        tensor = (
            cuda.to_device(context, array, name)
            if gpu and i not in controls
            else runtime.tensor_from_proto(numpy_helper.from_array(array, name))
        )
        context.put(name, tensor, "input")
    session.run(context)
    tensor = context.get("y")
    if gpu:
        used = cuda.used_kernel_names(context)
        if used != [f"onnx_light_cuda::{nodes[0].op_type}"] or tensor.device != "GPU0":
            raise AssertionError(
                f"Expected CUDA dispatch and GPU0 output, got {used} on {tensor.device}"
            )
        return cuda.to_host(tensor)
    if tensor.device != "CPU":
        raise AssertionError(f"Expected CPU reference output, got {tensor.device}")
    return numpy_helper.to_array(runtime.tensor_to_proto(tensor))


def compare(runtime_domain, op, seed):
    domain = "" if runtime_domain == "ai.onnx" else runtime_domain
    data, controls, attrs = generate(op, domain, np.random.default_rng(seed))
    values = iter(data)
    arrays = [
        controls[i] if i in controls else next(values) for i in range(len(data) + len(controls))
    ]
    names = [f"x{i}" for i in range(len(arrays))]
    nodes = cpu_nodes(op, domain, names, attrs, arrays)
    gpu_node = helper.make_node(op, names, ["y"], domain=domain, **attrs)
    expected = run(nodes, arrays, controls, gpu=False)
    actual = run([gpu_node], arrays, controls, gpu=True, domain=domain)
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(
            f"Expected {expected.shape} {expected.dtype}, got {actual.shape} {actual.dtype}"
        )
    if op in EXACT or actual.dtype.kind != "f":
        np.testing.assert_array_equal(actual, expected)
    else:
        tol = TOLERANCE.get(op, 2e-5)
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol, equal_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="append", type=int, help="override the checked-in seeds")
    parser.add_argument(
        "--rounds", default=1, type=int, help="consecutive seeds per initial seed"
    )
    parser.add_argument("--op", help="limit coverage to one operator name")
    parser.add_argument(
        "--no-sanitizer", action="store_true", help="run without compute-sanitizer"
    )
    args = parser.parse_args()
    if args.rounds < 1 or any(seed < 0 for seed in args.seed or []):
        parser.error("--rounds must be positive and --seed must be nonnegative")
    if not cuda.device_count():
        print("SKIP: no visible CUDA device", flush=True)
        return 0
    sanitizer = shutil.which("compute-sanitizer")
    if sanitizer and not args.no_sanitizer:
        return subprocess.run(
            [
                sanitizer,
                "--tool",
                "memcheck",
                "--error-exitcode",
                "1",
                sys.executable,
                __file__,
                "--no-sanitizer",
                *sys.argv[1:],
            ],
            check=False,
        ).returncode

    seeds = args.seed or [
        int(line)
        for line in Path(__file__).with_name("device_seeds.txt").read_text().splitlines()
    ]
    kernels = sorted({(k.domain, k.op_type) for k in cuda.registered_kernels()})
    kernels = [(domain, op) for domain, op in kernels if args.op is None or op == args.op]
    if not kernels:
        parser.error(f"no registered CUDA kernel matches {args.op!r}")
    for initial_seed in seeds:
        for seed in range(initial_seed, initial_seed + args.rounds):
            for domain, op in kernels:
                print(f"CUDA fuzz case: domain={domain}, op={op}, seed={seed}", flush=True)
                try:
                    compare(domain, op, seed)
                except Exception as exc:
                    exc.add_note(f"CUDA fuzz case: domain={domain}, op={op}, seed={seed}")
                    raise
    print(f"PASS: {len(kernels) * len(seeds) * args.rounds} CUDA/CPU differential cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
