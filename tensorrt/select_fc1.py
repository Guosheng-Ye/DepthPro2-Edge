"""Retain INT8 on selected DP2-S FC1 blocks in an export_fc1.py Q/DQ graph."""
import argparse
import re
from pathlib import Path

import onnx


def select_blocks(model, keep):
    """Prune Q/DQ pairs in-place while keeping the folded FP32 channel scales."""
    graph = model.graph
    producers = {out: n for n in graph.node for out in n.output}
    pairs = {}
    bypass = {}
    for node in graph.node:
        if node.op_type != "DequantizeLinear":
            continue
        match = re.search(r"/blocks\.(\d+)/mlp/fc1/", node.name)
        if not match:
            continue
        block = int(match[1])
        quant = producers.get(node.input[0])
        if quant is None or quant.op_type != "QuantizeLinear":
            raise ValueError(f"Expected an unoptimized Q/DQ pair at {node.name}")
        pairs[block] = pairs.get(block, 0) + 1
        if block not in keep:
            bypass[node.output[0]] = quant.input[0]
    if not keep or not keep <= pairs.keys():
        raise ValueError(f"Available FC1 blocks: {sorted(pairs)}")
    if any(count != 2 for count in pairs.values()):
        raise ValueError("Expected one activation and one weight Q/DQ pair per FC1")
    # Remove both weight and activation Q/DQ. Keep the already folded channel scaling.
    live = {out.name for out in graph.output}
    nodes = []
    for node in reversed(graph.node):
        if live.isdisjoint(node.output):
            continue
        for i, name in enumerate(node.input):
            if name in bypass:
                node.input[i] = bypass[name]
        nodes.append(node)
        live.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(nodes))
    for collection in [graph.initializer, graph.value_info]:
        remaining = [v for v in collection if v.name in live]
        del collection[:]
        collection.extend(remaining)
    return model


def save_selected(source, out, keep):
    model = select_blocks(onnx.load(source), set(keep))
    onnx.checker.check_model(model)
    onnx.save(model, out)
    print(f"Wrote {out} with INT8 FC1 blocks {sorted(set(keep))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--keep", type=int, nargs="+", required=True, help="zero-based block IDs")
    a = ap.parse_args()
    save_selected(a.source, a.out, a.keep)
