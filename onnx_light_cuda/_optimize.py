# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""CUDA-specific ONNX graph optimizations."""


def _count_consumers(graph):
    consumers = {}

    def visit(subgraph):
        for node in subgraph.node:
            for name in node.input:
                consumers[name] = consumers.get(name, 0) + 1
            for attribute in node.attribute:
                if attribute.HasField("g"):
                    visit(attribute.g)
                for nested in attribute.graphs:
                    visit(nested)
        for value in subgraph.output:
            consumers[value.name] = consumers.get(value.name, 0) + 1

    visit(graph)
    return consumers


def _is_onnx_node(node, op_type, inputs):
    return (
        node.domain in ("", "ai.onnx")
        and node.op_type == op_type
        and len(node.input) == inputs
        and len(node.output) == 1
    )


def _fuse_swiglu(node, producers, consumers, removed):
    if not _is_onnx_node(node, "Mul", 2):
        return
    left, right = node.input
    for silu_output, up in ((left, right), (right, left)):
        silu = producers.get(silu_output)
        if silu is None or consumers.get(silu_output) != 1 or not _is_onnx_node(silu, "Mul", 2):
            continue
        a, b = silu.input
        for sigmoid_output, gate in ((a, b), (b, a)):
            sigmoid = producers.get(sigmoid_output)
            if (
                sigmoid is not None
                and consumers.get(sigmoid_output) == 1
                and _is_onnx_node(sigmoid, "Sigmoid", 1)
                and sigmoid.input[0] == gate
            ):
                node.domain = "onnx_light_cuda"
                node.op_type = "SwiGLU"
                node.input.clear()
                node.input.extend([gate, up])
                removed.update((sigmoid_output, silu_output))
                return


def _keep_last_token_logits(graph, consumers):
    from onnx_light.onnx_lib import TensorProto, helper

    logits = next((value for value in graph.output if value.name == "logits"), None)
    nodes = list(graph.node)
    index = next((i for i, node in enumerate(nodes) if list(node.output) == ["logits"]), None)
    if index is None:
        raise ValueError("Last-token logits require a final MatMul producing logits.")
    head = nodes[index]
    weights = {tensor.name for tensor in graph.initializer if len(tensor.dims) == 2}
    if (
        logits is None
        or len(logits.type.tensor_type.shape.dim) != 3
        or consumers["logits"] != 1
        or (head.domain, head.op_type)
        not in {("", "MatMul"), ("ai.onnx", "MatMul"), ("onnx_light_cuda", "MatMulTransposedB")}
        or len(head.input) != 2
        or head.input[1] not in weights
    ):
        raise ValueError("Last-token logits require an unshared rank-3 MatMul logits output.")

    occupied = {
        value.name
        for values in (graph.input, graph.output, graph.initializer, graph.value_info)
        for value in values
    }
    occupied.update(name for node in graph.node for name in node.output)

    def fresh_name(base):
        name = base
        while name in occupied:
            name += "_"
        occupied.add(name)
        return name

    hidden, weight = head.input
    last_index = fresh_name("last_token_index")
    last_hidden = fresh_name("last_token_hidden")
    graph.initializer.append(helper.make_tensor(last_index, TensorProto.INT64, [1], [-1]))
    head.input.clear()
    head.input.extend([last_hidden, weight])
    nodes.insert(index, helper.make_node("Gather", [hidden, last_index], [last_hidden], axis=1))
    del graph.node[:]
    graph.node.extend(nodes)
    for value in (logits, *(info for info in graph.value_info if info.name == "logits")):
        dims = value.type.tensor_type.shape.dim
        if len(dims) == 3:
            dims[1].ClearField("dim_param")
            dims[1].dim_value = 1


def optimize_model_for_cuda(model, *, last_token_logits=False):
    """Returns a copy with static weight transposes and SwiGLU fused.

    The fused CUDA operator passes the original row-major weight to cuBLAS with
    a transpose flag, avoiding a full-sized transposed weight allocation per run.
    SwiGLU fusion preserves rounding at each eliminated intermediate.
    Unused optional outputs of ``SkipSimplifiedLayerNormalization`` do not
    require device storage.

    ``last_token_logits`` changes the output contract to one token per batch
    for generation. It requires a final MatMul with a static rank-2 weight.
    """
    optimized = model.__class__()
    optimized.CopyFrom(model)
    graph = optimized.graph
    initializers = {tensor.name for tensor in graph.initializer}
    consumers = _count_consumers(graph)
    producers = {}
    for node in graph.node:
        for name in node.output:
            producers[name] = node

    graph_outputs = {value.name for value in graph.output}
    modern_broadcast = any(
        opset.domain in ("", "ai.onnx") and opset.version >= 7 for opset in optimized.opset_import
    )
    removed = set()
    for node in graph.node:
        if modern_broadcast:
            _fuse_swiglu(node, producers, consumers, removed)
        if node.domain == "com.microsoft" and node.op_type == "SkipSimplifiedLayerNormalization":
            outputs = list(node.output)
            for index in range(1, len(outputs)):
                if not consumers.get(outputs[index]):
                    outputs[index] = ""
            while len(outputs) > 1 and not outputs[-1]:
                outputs.pop()
            if outputs != list(node.output):
                node.output.clear()
                node.output.extend(outputs)
        if not _is_onnx_node(node, "MatMul", 2):
            continue
        transpose = producers.get(node.input[1])
        if (
            transpose is None
            or not _is_onnx_node(transpose, "Transpose", 1)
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
    if last_token_logits:
        _keep_last_token_logits(graph, consumers)
    return optimized
