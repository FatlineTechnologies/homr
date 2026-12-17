#!/usr/bin/env python3
"""homr's decoder, rearranged to run faster, from homr's own weights: the scores of the symbols come out the same to the
last bit, and where on the staff it looked the same to 0.0004 of a pixel.

  python -I android/homr/faster.py DECODER OUT_DIR      with the packages in faster.txt; fetch.sh does it

homr's quantised decoder keeps what it looks up of the staff (its cross-attention keys and values, 42 MB) among its caches.
It copies them whole at each symbol, to add the staff's first position once more: most of its time and memory. Here it is
two networks: decoder-staff.onnx, run once a staff on what the encoder gave, makes them; decoder-step.onnx, run at each
symbol, only reads them, and repeats the first position in the sums. Those are done in the order ONNX Runtime does them for homr: in another order the
last bits change, the decoder's 8-bit rounding makes that 0.05 in its scores, and a few symbols in a hundred come out
different on a hard page.
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

POSITIONS = 1280
HEADS, WIDTH = 8, 64
SPARE = 16  # rows of the first position after the keys: with only one, ONNX Runtime would take another sum for it


def save(model, path):
    del model.graph.value_info[:]
    onnx.checker.check_model(model)
    with open(path, "wb") as f:
        f.write(model.SerializeToString(deterministic=True))


def halved(model):
    """The part run once a staff, and the part run at each symbol."""
    g = model.graph
    made = {o: n for n in g.node for o in n.output}
    init = {t.name: t for t in g.initializer}
    cross = [n for n in g.node if n.op_type == "MultiHeadAttention" and int(n.output[1].removeprefix("cache_out")) % 4 == 2]
    assert len(cross) == 8, len(cross)

    # Once a staff.
    nodes, weights, given = [], {}, {}

    def ints(name, *v):
        weights[name] = nh.from_array(np.array(v, np.int64), name)
        return name

    nodes.append(h.make_node("Cast", ["encoded"], ["context"], to=T.FLOAT, name="context"))
    nodes.append(h.make_node("Slice", ["context", ints("zero", 0), ints("one", 1), ints("axis", 1)], ["first"], name="first"))
    copied = set()

    def copy(value, prefix, source):
        """The nodes that make [value] out of the context, again, out of [source]."""
        if value == "context":
            return source
        if value in init:
            weights[value] = init[value]
            return value
        n = made[value]
        if (prefix, n.name) not in copied:
            copied.add((prefix, n.name))
            inputs = [copy(i, prefix, source) for i in n.input]
            c = onnx.NodeProto()
            c.CopyFrom(n)
            c.name = prefix + n.name
            c.ClearField("input")
            c.input.extend(inputs)
            c.ClearField("output")
            c.output.extend([prefix + o for o in n.output])
            nodes.append(c)
        return prefix + value

    def heads(value, rows, name):
        """1 x rows x 512 as 8 x rows x 64."""
        nodes.append(h.make_node("Reshape", [value, ints(f"rows{rows}", rows, HEADS, WIDTH)], [name + "_split"], name=name + "_split"))
        nodes.append(h.make_node("Transpose", [name + "_split"], [name], perm=[1, 0, 2], name=name))
        return name

    for n in cross:
        k, v = (o.replace("cache_out", "staff") for o in n.output[1:3])
        once = heads(copy(n.input[1], "first_", "first"), 1, k + "_once")
        nodes.append(h.make_node("Expand", [once, ints("spare", HEADS, SPARE, WIDTH)], [k + "_spare"], name=k + "_spare"))
        nodes.append(h.make_node("Concat", [heads(copy(n.input[1], "all_", "context"), POSITIONS, k + "_all"), k + "_spare"], [k], axis=1, name=k))
        heads(copy(n.input[2], "all_", "context"), POSITIONS, v)
        heads(copy(n.input[2], "first_", "first"), 1, v + "_first")
        given[k] = [HEADS, POSITIONS + SPARE, WIDTH]
        given[v] = [HEADS, POSITIONS, WIDTH]
        given[v + "_first"] = [HEADS, 1, WIDTH]

    # At each symbol. cache_len: the symbols before it, which is how often homr has repeated the first position.
    step = onnx.ModelProto()
    step.CopyFrom(model)
    s = step.graph
    fixed, body = {}, []

    def const(name, *v):
        fixed[name] = nh.from_array(np.array(v, np.int64), name)
        return name

    def op(kind, inputs, out, domain="", outputs=None, **attributes):
        body.append(h.make_node(kind, inputs, outputs or [out], name=out, domain=domain, **attributes))
        return out

    op("Concat", [const("times_heads", HEADS, 1), "cache_len"], "times_scores", axis=0)
    op("Concat", ["cache_len", const("times_width", WIDTH)], "times_values", axis=0)
    op("Concat", [const("times_rows", HEADS), "cache_len"], "times_flat", axis=0)
    part = dict(to=const("positions", POSITIONS), zero=const("none", 0), last=const("last", 2), one=const("next", POSITIONS + 1), end=const("end", 2**40))
    crossed = {n.output[1]: n for n in cross}
    chances = {}
    for n in s.node:
        if n.op_type == "MultiHeadAttention" and n.output[1] in crossed:
            assert not any(n.input[3:6]) and [a.name for a in n.attribute] == ["num_heads"], n
            x = n.output[1].replace("cache_out", "cross")
            k, v = (o.replace("cache_out", "staff") for o in n.output[1:3])
            q = op("Reshape", [n.input[0], const("query", HEADS, 1, WIDTH)], x + "_q")
            all_ = op("FusedMatMul", [q, k], x + "_all", "com.microsoft", alpha=WIDTH**-0.5, transB=1)
            staff = op("Slice", [all_, part["zero"], part["to"], part["last"]], x + "_staff")
            first = op("Slice", [all_, part["to"], part["one"], part["last"]], x + "_first")
            again = op("Expand", [first, "times_scores"], x + "_again")
            chance = chances[n.output[1]] = op("Softmax", [op("Concat", [staff, again], x + "_scores", axis=2)], x + "_chance", axis=-1)
            seen = op("MatMul", [op("Slice", [chance, part["zero"], part["to"], part["last"]], x + "_there"), v], x + "_seen")
            rest = op("Slice", [chance, part["to"], part["end"], part["last"]], x + "_rest")
            each = lambda value, shape, name: op("Split", [op("Reshape", [value, shape], name, allowzero=1)], name + "_split", outputs=[f"{name}{i}" for i in range(HEADS)], axis=0, num_outputs=HEADS)
            flat = const("flat", HEADS, WIDTH)
            each(seen, flat, x + "_sum")
            each(rest, "times_flat", x + "_part")
            each(v + "_first", flat, x + "_value")
            for i in range(HEADS):
                values = op("Expand", [f"{x}_value{i}", "times_values"], f"{x}_values{i}")
                op("Gemm", [f"{x}_part{i}", values, f"{x}_sum{i}"], f"{x}_out{i}")
            op("Reshape", [op("Concat", [f"{x}_out{i}" for i in range(HEADS)], x + "_outs", axis=1), const("whole", 1, 1, HEADS * WIDTH)], n.output[0])
            continue
        if n.op_type == "Softmax" and "/attend/" in n.name:  # where on the staff the symbol is: the same once more
            scaled = made[n.input[0]]
            product = made[scaled.input[0]]
            assert (scaled.op_type, product.op_type) == ("Mul", "Einsum") and nh.to_array(init[scaled.input[1]]) == WIDTH**-0.5
            op("Reshape", [chances[product.input[1]], const("batch", 1, HEADS, 1, -1)], n.output[0])
            continue
        body.append(n)

    # Only what still leads to an output.
    outs = [o for o in s.output if o.name not in {c for n in cross for c in n.output[1:3]}]
    want, kept = {o.name for o in outs}, []
    for n in reversed(body):
        if any(o in want for o in n.output):
            kept.append(n)
            want.update(n.input)
    kept.reverse()
    staffs = [h.make_tensor_value_info(k, T.FLOAT, v) for k, v in given.items()]
    ins = [i for i in s.input if i.name in want] + staffs
    used = [t for t in [*s.initializer, *fixed.values()] if t.name in want]
    for field, new in (("node", kept), ("input", ins), ("output", outs), ("initializer", used)):
        new = [type(x).FromString(x.SerializeToString()) for x in new]
        s.ClearField(field)
        getattr(s, field).extend(new)

    start = onnx.ModelProto()
    start.CopyFrom(model)
    start.graph.CopyFrom(h.make_graph(nodes, "staff", [h.make_tensor_value_info("encoded", T.FLOAT16, [1, POSITIONS, HEADS * WIDTH])], staffs, list(weights.values())))
    return start, step


if __name__ == "__main__":
    decoder, out = sys.argv[1:]
    start, step = halved(onnx.load(decoder))
    save(start, f"{out}/decoder-staff.onnx")
    save(step, f"{out}/decoder-step.onnx")
