from pathlib import Path
import sys
import unittest

import onnx
from onnx import TensorProto, helper
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tensorrt"))
from export_fc1 import QuantFC1
from select_fc1 import select_blocks


def toy_graph():
    # Two FC1s, each with an activation and a weight Q/DQ pair.
    nodes = []
    constants = [
        helper.make_tensor("scale", TensorProto.FLOAT, [], [0.1]),
        helper.make_tensor("zero", TensorProto.INT8, [], [0]),
        helper.make_tensor("weight", TensorProto.FLOAT, [2, 2], [1., 0., 0., 1.]),
    ]
    x = "input"
    for i in (0, 1):
        prefix = f"/blocks.{i}/mlp/fc1/"
        args = []
        for j, source in enumerate((x, "weight")):
            key = f"{i}_{j}"
            for op in ("QuantizeLinear", "DequantizeLinear"):
                result = op + key
                nodes.append(helper.make_node(op, [source, "scale", "zero"], [result], name=prefix + result))
                source = result
            args.append(source)
        x = f"y{i}"
        nodes.append(helper.make_node("MatMul", args, [x]))
    def value(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2])
    graph = helper.make_graph(nodes, "toy", [value("input")], [value(x)], constants)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


class QuantizationTest(unittest.TestCase):
    def test_keep_both_activation_and_weight(self):
        model = select_blocks(toy_graph(), {1})
        onnx.checker.check_model(model)
        quant = [n for n in model.graph.node if n.op_type in {"QuantizeLinear", "DequantizeLinear"}]
        self.assertEqual(len(quant), 4)
        self.assertTrue(all("/blocks.1/" in n.name for n in quant))
        self.assertEqual(list(model.graph.node[0].input), ["input", "weight"])

    def test_wrong_block(self):
        with self.assertRaisesRegex(ValueError, "Available FC1"):
            select_blocks(toy_graph(), {9})

    @torch.no_grad()
    def test_fold_before_rounding(self):
        torch.manual_seed(9)
        norm, fc = nn.LayerNorm(8), nn.Linear(8, 12)
        x = torch.randn(2, 16, 8)
        expected = fc(norm(x))
        q = QuantFC1(norm, fc, norm(x).abs().amax((0, 1)))
        torch.testing.assert_close(nn.functional.linear(norm(x), q.weight, q.bias), expected)
        self.assertTrue(torch.isfinite(q(norm(x))).all())

    @torch.no_grad()
    def test_zero_calibration_channels(self):
        norm, fc = nn.LayerNorm(8), nn.Linear(8, 4)
        fc.weight[1].zero_()
        q = QuantFC1(norm, fc, torch.zeros(8))
        self.assertGreater(q.input_scale, 0)
        self.assertTrue((q.scales > 0).all())
