import unittest

import torch
from torch import nn

from bpu.export import TokenScaledLN, scale_layernorms


class LayerNormTest(unittest.TestCase):
    def test_prefix_image_and_low_variance_tokens(self):
        torch.manual_seed(8)
        x = torch.randn(1, 16, 32)
        x[:, :5] *= 1e3
        x[:, 5] = 0
        x[:, 6] *= 1e-5
        x[:, 7] = 3.0
        ln = nn.LayerNorm(32, eps=1e-6)
        with torch.no_grad():
            ln.weight.normal_()
            ln.bias.normal_()
        torch.testing.assert_close(TokenScaledLN(ln)(x), ln(x), atol=2e-5, rtol=2e-5)

    def test_all_encoder_norms_rewritten(self):
        model = nn.Module()
        model.encoder = nn.Module()
        blocks = model.encoder.blocks = nn.ModuleList([nn.Module() for _ in range(12)])
        for block in blocks:
            block.norm1, block.norm2 = nn.LayerNorm(8), nn.LayerNorm(8)
        scale_layernorms(model)
        self.assertEqual(sum(isinstance(layer, TokenScaledLN) for layer in model.modules()), 24)
