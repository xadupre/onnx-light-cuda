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


_FLOAT = 1


def _graph_references(graph):
    names = {value.name for value in graph.output}
    for node in graph.node:
        names.update(node.input)
        for attribute in node.attribute:
            if attribute.HasField("g"):
                names.update(_graph_references(attribute.g))
            for nested in attribute.graphs:
                names.update(_graph_references(nested))
    return names


class _Rewriter:
    """Indexes a graph for local rewrites of its top-level nodes.

    A fused node replaces the last node of its pattern, identified by that
    node's first output, and every other matched node is removed.
    """

    def __init__(self, model):
        from onnx_light.onnx_lib import numpy_helper

        self.numpy_helper = numpy_helper
        self.graph = model.graph
        self.opset = next(
            (entry.version for entry in model.opset_import if entry.domain in ("", "ai.onnx")),
            1,
        )
        self.nodes = list(self.graph.node)
        self.initializers = {tensor.name: tensor for tensor in self.graph.initializer}
        self.consumers = _count_consumers(self.graph)
        self.outputs = {value.name for value in self.graph.output}
        self.producers = {}
        self.users = {}
        for node in self.nodes:
            for name in node.output:
                if name:
                    self.producers[name] = node
            for name in node.input:
                if name:
                    self.users.setdefault(name, []).append(node)
        self.types = {
            value.name: value.type.tensor_type.elem_type
            for values in (self.graph.input, self.graph.value_info, self.graph.output)
            for value in values
            if value.type.HasField("tensor_type") and value.type.tensor_type.elem_type
        }
        self.types.update((name, tensor.data_type) for name, tensor in self.initializers.items())
        self.removed = set()
        self.replacements = {}

    def node(self, name, op_type, inputs=None):
        """Returns the producer of ``name`` if it is an unremoved ONNX ``op_type`` node."""
        node = self.producers.get(name)
        if (
            node is None
            or node.domain not in ("", "ai.onnx")
            or node.op_type != op_type
            or (inputs is not None and len(node.input) != inputs)
            or node.output[0] in self.removed
            or node.output[0] in self.replacements
        ):
            return None
        return node

    def exclusive(self, name, uses=1):
        """Tells if ``name`` is not a graph output and has exactly ``uses`` uses."""
        return name not in self.outputs and self.consumers.get(name) == uses

    def constant(self, name):
        tensor = self.initializers.get(name)
        return None if tensor is None else self.numpy_helper.to_array(tensor)

    def scalar(self, name):
        value = self.constant(name)
        return None if value is None or value.size != 1 else value.reshape(-1)[0].item()

    def ints(self, name):
        value = self.constant(name)
        return None if value is None or value.dtype.kind not in "iu" else value.ravel().tolist()

    @staticmethod
    def attribute(node, name, default=None):
        from onnx_light.onnx_lib import helper

        for attribute in node.attribute:
            if attribute.name == name:
                return helper.get_attribute_value(attribute)
        return default

    def elem_type(self, name, depth=0):
        """Returns the element type of ``name`` when local inference finds it, else 0."""
        if name in self.types:
            return self.types[name]
        node = self.producers.get(name)
        if node is None or depth > 64:
            return 0
        op = (node.domain if node.domain != "ai.onnx" else "", node.op_type)
        if op == ("", "Cast"):
            result = self.attribute(node, "to", 0)
        elif op in {
            ("", "Add"),
            ("", "Sub"),
            ("", "Mul"),
            ("", "Div"),
            ("", "MatMul"),
            ("", "Gather"),
            ("", "Reshape"),
            ("", "Transpose"),
            ("", "Identity"),
            ("", "Squeeze"),
            ("", "Unsqueeze"),
            ("", "Concat"),
            ("", "Sigmoid"),
            ("", "Softmax"),
            ("onnx_light_cuda", "MatMulTransposedB"),
            ("onnx_light_cuda", "SwiGLU"),
            ("onnx_light_cuda", "Attention"),
            ("onnx_light_cuda", "RMSNormalization"),
            ("onnx_light_cuda", "SkipSimplifiedLayerNormalization"),
            ("intermediate", "HalfRotaryEmbedding"),
        }:
            result = self.elem_type(node.input[0], depth + 1) if node.input else 0
        else:
            result = 0
        self.types[name] = result
        return result

    def anchors(self, op_type, inputs):
        """Yields unmatched ONNX ``op_type`` nodes with ``inputs`` inputs."""
        for node in self.nodes:
            if (
                _is_onnx_node(node, op_type, inputs)
                and node.output[0] not in self.replacements
                and node.output[0] not in self.removed
            ):
                yield node

    def replace(self, anchor, fused, matched):
        """Replaces ``anchor`` by ``fused`` and removes the other ``matched`` nodes."""
        self.replacements[anchor.output[0]] = fused
        self.removed.update(node.output[0] for node in matched if node is not anchor)

    def apply(self, optimized):
        if not self.replacements and not self.removed:
            return
        nodes = []
        for node in self.nodes:
            key = node.output[0] if len(node.output) else None
            if key in self.replacements:
                nodes.append(self.replacements[key])
            elif key not in self.removed:
                nodes.append(node)
        nodes = _sort_nodes(self.graph, nodes)
        del self.graph.node[:]
        self.graph.node.extend(nodes)
        if any(
            node.domain == "onnx_light_cuda" for node in self.replacements.values()
        ) and not any(item.domain == "onnx_light_cuda" for item in optimized.opset_import):
            optimized.opset_import.add(domain="onnx_light_cuda", version=1)


def _sort_nodes(graph, nodes):
    """Returns ``nodes`` in topological order, keeping the original order where valid."""
    import heapq

    produced = {name: index for index, node in enumerate(nodes) for name in node.output if name}
    dependents = [[] for _ in nodes]
    pending = [0] * len(nodes)
    for index, node in enumerate(nodes):
        names = set(node.input)
        for attribute in node.attribute:
            if attribute.HasField("g"):
                names.update(_graph_references(attribute.g))
            for nested in attribute.graphs:
                names.update(_graph_references(nested))
        sources = {produced[name] for name in names if name in produced} - {index}
        pending[index] = len(sources)
        for source in sources:
            dependents[source].append(index)
    ready = [index for index, count in enumerate(pending) if count == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        index = heapq.heappop(ready)
        order.append(nodes[index])
        for dependent in dependents[index]:
            pending[dependent] -= 1
            if pending[dependent] == 0:
                heapq.heappush(ready, dependent)
    if len(order) != len(nodes):
        raise RuntimeError("CUDA graph rewrites produced a cycle.")
    return order


def _fuse_rms_normalization(rw):
    """Fuses ``Cast? -> Mul|Pow -> ReduceMean -> Add -> Sqrt -> Div -> Cast? -> Mul``.

    A residual ``Add`` feeding the normalization becomes a skip input whose
    sum remains available to other consumers.
    """
    from onnx_light.onnx_lib import helper

    for anchor in rw.anchors("Mul", 2):
        for normalized, weight in (anchor.input, reversed(anchor.input)):
            tensor = rw.initializers.get(weight)
            if tensor is None or len(tensor.dims) != 1 or not rw.exclusive(normalized):
                continue
            matched = [anchor]
            cast_back = rw.node(normalized, "Cast", 1)
            if cast_back is not None:
                if rw.attribute(cast_back, "to") != tensor.data_type:
                    continue
                matched.append(cast_back)
                normalized = cast_back.input[0]
                if not rw.exclusive(normalized):
                    continue
            div = rw.node(normalized, "Div", 2)
            if div is None or not rw.exclusive(div.input[1]):
                continue
            upcast, root = div.input
            sqrt = rw.node(root, "Sqrt", 1)
            plus = sqrt and rw.node(sqrt.input[0], "Add", 2)
            if plus is None or not rw.exclusive(sqrt.input[0]):
                continue
            mean_name, epsilon = plus.input
            if rw.scalar(epsilon) is None:
                mean_name, epsilon = epsilon, mean_name
            epsilon = rw.scalar(epsilon)
            mean = rw.node(mean_name, "ReduceMean")
            if epsilon is None or mean is None or not rw.exclusive(mean_name):
                continue
            axes = rw.attribute(mean, "axes")
            if rw.opset >= 18 and len(mean.input) == 2:
                axes = rw.ints(mean.input[1])
            elif len(mean.input) != 1:
                continue
            if axes is None or list(axes) != [-1] or rw.attribute(mean, "keepdims", 1) != 1:
                continue
            square = rw.node(mean.input[0], "Mul", 2) or rw.node(mean.input[0], "Pow", 2)
            if square is None or not rw.exclusive(mean.input[0]):
                continue
            if square.op_type == "Mul":
                if list(square.input) != [upcast, upcast]:
                    continue
                uses = 3
            elif square.input[0] != upcast or rw.scalar(square.input[1]) != 2:
                continue
            else:
                uses = 2
            matched += [div, sqrt, plus, mean, square]
            x = upcast
            if cast_back is not None:
                cast = rw.node(upcast, "Cast", 1)
                if (
                    cast is None
                    or rw.attribute(cast, "to") != _FLOAT
                    or not rw.exclusive(upcast, uses)
                    or rw.elem_type(cast.input[0]) != tensor.data_type
                ):
                    continue
                matched.append(cast)
                x = cast.input[0]
            residual = rw.node(x, "Add", 2)
            if (
                residual is not None
                and not any(name in rw.initializers for name in residual.input)
                and all(rw.elem_type(name) == tensor.data_type for name in residual.input)
            ):
                matched.append(residual)
                fused = helper.make_node(
                    "SkipSimplifiedLayerNormalization",
                    [*residual.input, weight],
                    [anchor.output[0], "", "", "" if rw.exclusive(x) else x],
                    domain="onnx_light_cuda",
                    epsilon=float(epsilon),
                )
                while not fused.output[-1]:
                    outputs = list(fused.output)[:-1]
                    fused.output.clear()
                    fused.output.extend(outputs)
            else:
                fused = helper.make_node(
                    "RMSNormalization",
                    [x, weight],
                    [anchor.output[0]],
                    domain="onnx_light_cuda",
                    axis=-1,
                    epsilon=float(epsilon),
                )
            rw.replace(anchor, fused, matched)
            break


def _fuse_upcast_swiglu(rw):
    """Fuses ``Cast(gate, FLOAT) -> Sigmoid -> Mul -> Cast -> Mul(up)`` into SwiGLU."""
    from onnx_light.onnx_lib import helper

    for anchor in rw.anchors("Mul", 2):
        for activated, up in (anchor.input, reversed(anchor.input)):
            cast_back = rw.node(activated, "Cast", 1)
            if cast_back is None or not rw.exclusive(activated):
                continue
            silu = rw.node(cast_back.input[0], "Mul", 2)
            if silu is None or not rw.exclusive(cast_back.input[0]):
                continue
            for upcast, sigmoid_name in (silu.input, reversed(silu.input)):
                sigmoid = rw.node(sigmoid_name, "Sigmoid", 1)
                cast = rw.node(upcast, "Cast", 1)
                if (
                    sigmoid is None
                    or cast is None
                    or sigmoid.input[0] != upcast
                    or not rw.exclusive(sigmoid_name)
                    or not rw.exclusive(upcast, 2)
                    or rw.attribute(cast, "to") != _FLOAT
                ):
                    continue
                gate = cast.input[0]
                kind = rw.elem_type(gate)
                if not kind or rw.attribute(cast_back, "to") != kind:
                    continue
                fused = helper.make_node(
                    "SwiGLU", [gate, up], [anchor.output[0]], domain="onnx_light_cuda"
                )
                rw.replace(anchor, fused, [anchor, cast_back, silu, sigmoid, cast])
                break
            if anchor.output[0] in rw.replacements:
                break


def _repeated_cache(rw, name):
    """Matches ``Concat(past, current)`` optionally repeated by ``Unsqueeze/Tile/Reshape``.

    Returns the concat node, the repeat count, the reshape target shape (empty
    without repetition) and the matched repeat nodes.
    """
    repeats, matched, shape = 0, [], []
    reshape = rw.node(name, "Reshape", 2)
    if reshape is not None:
        if not rw.exclusive(name):
            return None
        tile = rw.node(reshape.input[0], "Tile", 2)
        unsqueeze = tile and rw.node(tile.input[0], "Unsqueeze")
        if unsqueeze is None or not (
            rw.exclusive(reshape.input[0]) and rw.exclusive(tile.input[0])
        ):
            return None
        axes = (
            rw.ints(unsqueeze.input[1])
            if len(unsqueeze.input) == 2
            else rw.attribute(unsqueeze, "axes")
        )
        tiles = rw.ints(tile.input[1])
        shape = rw.ints(reshape.input[1])
        if (
            axes is None
            or list(axes) != [2]
            or tiles is None
            or len(tiles) != 5
            or tiles[:2] != [1, 1]
            or tiles[3:] != [1, 1]
            or tiles[2] < 1
            or shape is None
            or len(shape) != 4
            or shape[0] != 0
            or shape[1] <= 0
            or shape[2] != -1
            or shape[3] <= 0
            or rw.attribute(reshape, "allowzero", 0) != 0
        ):
            return None
        repeats, matched, name = tiles[2], [reshape, tile, unsqueeze], unsqueeze.input[0]
    concat = rw.node(name, "Concat", 2)
    if concat is None or rw.attribute(concat, "axis") not in (2, -2):
        return None
    return concat, repeats, shape, matched


def _attention_scores(rw, scores, values):
    """Matches ``MatMul(q, Transpose(K)) * scale`` and the repeated K and V caches."""
    scale, matched = 1.0, []
    scaled = rw.node(scores, "Mul", 2) or rw.node(scores, "Div", 2)
    if scaled is not None:
        product, factor = scaled.input
        if scaled.op_type == "Mul" and rw.scalar(factor) is None:
            product, factor = factor, product
        factor = rw.scalar(factor)
        if factor is None or factor == 0 or not rw.exclusive(product):
            return None
        scale = float(factor) if scaled.op_type == "Mul" else 1.0 / float(factor)
        matched.append(scaled)
        scores = product
    product = rw.node(scores, "MatMul", 2)
    if product is None:
        return None
    query, transposed = product.input
    transpose = rw.node(transposed, "Transpose", 1)
    if (
        transpose is None
        or not rw.exclusive(transposed)
        or list(rw.attribute(transpose, "perm", [])) != [0, 1, 3, 2]
    ):
        return None
    keys = _repeated_cache(rw, transpose.input[0])
    values = _repeated_cache(rw, values)
    if (
        keys is None
        or values is None
        or keys[1] != values[1]
        or keys[0] is values[0]
        or (keys[1] and keys[2][1] != values[2][1])
    ):
        return None
    matched += [product, transpose, *keys[3], *values[3]]
    return scale, query, keys, values, matched


def _fuse_attention(rw):
    """Fuses a decomposed attention with a KV cache into one ``Attention`` node.

    The pattern is ``MatMul(Softmax(MatMul(q, Transpose(K)) * scale + mask), V)``
    with optional casts around the Softmax, where ``K`` and ``V`` concatenate
    past and current caches along the sequence axis and may repeat KV heads
    for grouped-query attention.
    """
    from onnx_light.onnx_lib import helper

    for anchor in rw.anchors("MatMul", 2):
        probabilities = anchor.input[0]
        matched = [anchor]
        cast_back = rw.node(probabilities, "Cast", 1)
        if cast_back is not None:
            matched.append(cast_back)
            if not rw.exclusive(probabilities):
                continue
            probabilities = cast_back.input[0]
        softmax = rw.node(probabilities, "Softmax", 1)
        if softmax is None or not rw.exclusive(probabilities):
            continue
        axis = rw.attribute(softmax, "axis", -1 if rw.opset >= 13 else 1)
        if axis not in (-1, 3):
            continue
        matched.append(softmax)
        scores = softmax.input[0]
        cast = rw.node(scores, "Cast", 1)
        if (cast is None) != (cast_back is None):
            continue
        if cast is not None:
            if rw.attribute(cast, "to") != _FLOAT or not rw.exclusive(scores):
                continue
            matched.append(cast)
            scores = cast.input[0]
        if not rw.exclusive(scores):
            continue
        candidates = [(scores, "", [])]
        plus = rw.node(scores, "Add", 2)
        if plus is not None:
            candidates = [
                (candidate, mask, [plus])
                for candidate, mask in (plus.input, reversed(plus.input))
                if rw.exclusive(candidate)
            ]
        found = next(
            (
                (mask, extra, source)
                for candidate, mask, extra in candidates
                if (source := _attention_scores(rw, candidate, anchor.input[1])) is not None
            ),
            None,
        )
        if found is None:
            continue
        mask, extra, (scale, query, keys, values, nodes) = found
        matched += extra + nodes
        key_cache, value_cache = keys[0], values[0]
        attributes: dict[str, object] = {"scale": scale}
        if keys[1]:
            # The kernel checks the reshape target at runtime: a mismatch would
            # mean the decomposed graph regrouped heads instead of repeating them.
            attributes["kv_repeats"] = keys[1]
            attributes["kv_repeated_shape"] = [keys[2][1], keys[2][3], values[2][3]]
        fused = helper.make_node(
            "Attention",
            [
                query,
                key_cache.input[1],
                value_cache.input[1],
                mask,
                key_cache.input[0],
                value_cache.input[0],
            ],
            [anchor.output[0], key_cache.output[0], value_cache.output[0]],
            domain="onnx_light_cuda",
            **attributes,
        )
        matched += [key_cache, value_cache]
        rw.replace(anchor, fused, matched)


def _bypass_output_identities(model):
    """Lets the producer of an ``Identity`` graph output write that output directly."""
    graph = model.graph
    consumers = _count_consumers(graph)
    nodes = list(graph.node)
    producers = {name: node for node in nodes for name in node.output if name}
    users = {}
    for node in nodes:
        for name in node.input:
            users.setdefault(name, []).append(node)
    graph_inputs = {value.name for value in graph.input}
    graph_inputs.update(tensor.name for tensor in graph.initializer)
    outputs = {value.name for value in graph.output}
    removed, renamed_infos = [], set()
    for node in nodes:
        if not _is_onnx_node(node, "Identity", 1) or node.output[0] not in outputs:
            continue
        source, target = node.input[0], node.output[0]
        producer = producers.get(source)
        top_level_uses = sum(list(user.input).count(source) for user in users.get(source, ()))
        if (
            producer is None
            or source in outputs
            or source in graph_inputs
            or top_level_uses != consumers.get(source)
        ):
            continue
        for user in users[source]:
            if user is node:
                continue
            inputs = [target if name == source else name for name in user.input]
            user.input.clear()
            user.input.extend(inputs)
        renamed = [target if name == source else name for name in producer.output]
        producer.output.clear()
        producer.output.extend(renamed)
        producers[target] = producer
        users.setdefault(target, []).extend(users.pop(source))
        renamed_infos.add(source)
        removed.append(node)
    if renamed_infos:
        # The graph output already describes each renamed value.
        infos = [info for info in graph.value_info if info.name not in renamed_infos]
        del graph.value_info[:]
        graph.value_info.extend(infos)
    if removed:
        retained = [node for node in nodes if not any(node is other for other in removed)]
        del graph.node[:]
        graph.node.extend(retained)


def optimize_model_for_cuda(model, *, last_token_logits=False):
    """Returns a copy with static weight transposes and decomposed subgraphs fused.

    The fused CUDA operator passes the original row-major weight to cuBLAS with
    a transpose flag, avoiding a full-sized transposed weight allocation per run.
    SwiGLU fusion preserves rounding at each eliminated intermediate.

    Decomposed RMS normalizations (optionally behind a residual ``Add``),
    float-upcast SwiGLU activations and attentions with a concatenated KV cache
    (optionally repeated for grouped-query attention) become single
    ``onnx_light_cuda`` nodes, and ``Identity`` graph outputs let their producer
    write the output directly. These fusions only apply when every eliminated
    intermediate has no other consumer. They reduce kernel launches per step;
    the fused kernels compute in float32 without rounding eliminated
    intermediates, so results may differ from the decomposed graph by a few
    units in the last place.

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
    for fusion in (_fuse_rms_normalization, _fuse_upcast_swiglu, _fuse_attention):
        rewriter = _Rewriter(optimized)
        fusion(rewriter)
        rewriter.apply(optimized)
    _bypass_output_identities(optimized)
    if last_token_logits:
        _keep_last_token_logits(graph, _count_consumers(graph))
    return optimized
