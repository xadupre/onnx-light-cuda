# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""CUDA-specific ONNX graph optimizations."""


def optimize_model_for_cuda(model):
    """Returns a copy with static ``MatMul(Transpose(weight))`` nodes fused.

    The fused CUDA operator passes the original row-major weight to cuBLAS with
    a transpose flag, avoiding a full-sized transposed weight allocation per run.
    """
    optimized = model.__class__()
    optimized.CopyFrom(model)
    graph = optimized.graph
    initializers = {tensor.name for tensor in graph.initializer}
    consumers = {}
    producers = {}

    def count_consumers(subgraph):
        for node in subgraph.node:
            for name in node.input:
                consumers[name] = consumers.get(name, 0) + 1
            for attribute in node.attribute:
                if attribute.HasField("g"):
                    count_consumers(attribute.g)
                for nested in attribute.graphs:
                    count_consumers(nested)
        for value in subgraph.output:
            consumers[value.name] = consumers.get(value.name, 0) + 1

    count_consumers(graph)
    for node in graph.node:
        for name in node.output:
            producers[name] = node

    graph_outputs = {value.name for value in graph.output}
    removed = set()
    for node in graph.node:
        if node.domain not in ("", "ai.onnx") or node.op_type != "MatMul" or len(node.input) != 2:
            continue
        transpose = producers.get(node.input[1])
        if (
            transpose is None
            or transpose.domain not in ("", "ai.onnx")
            or transpose.op_type != "Transpose"
            or len(transpose.input) != 1
            or len(transpose.output) != 1
            or consumers.get(node.input[1]) != 1
            or node.input[1] in graph_outputs
            or transpose.input[0] not in initializers
        ):
            continue
        tensor = next(t for t in graph.initializer if t.name == transpose.input[0])
        if len(tensor.dims) != 2:
            continue
        permutation = next(
            (
                list(attribute.ints)
                for attribute in transpose.attribute
                if attribute.name == "perm"
            ),
            [1, 0],
        )
        if permutation != [1, 0]:
            continue
        inputs = list(node.input)
        inputs[1] = transpose.input[0]
        node.input.clear()
        node.input.extend(inputs)
        node.domain = "onnx_light_cuda"
        node.op_type = "MatMulTransposedB"
        removed.add(transpose.output[0])

    if removed:
        retained = [
            node for node in graph.node if not any(name in removed for name in node.output)
        ]
        del graph.node[:]
        graph.node.extend(retained)
        if not any(item.domain == "onnx_light_cuda" for item in optimized.opset_import):
            optimized.opset_import.add(domain="onnx_light_cuda", version=1)
    return optimized
