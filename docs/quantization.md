# Preserving LayerNorm on the S100P

[简体中文](quantization.zh-CN.md) · [Exporter](../bpu/export.py) · [Measurements](results/layernorm.json)

A global scale change can leave cosine similarity at 1. If inverse depth doubles across a frame, the reported distances halve. That is why an early cosine score of 0.996 warranted a depth check.

![Token amplitude and simulated INT16 rounding by layer](figures/layernorm.png)

## Where values disappear

The [experiment](../bpu/layernorm_study.py) records inputs to both LayerNorms in all 12 encoder blocks on every sixth frame of the [public sequence](benchmark.md), eight images total. Each band in the chart covers a block with Norm 1 on the left and Norm 2 on the right. Block IDs start at zero.

- The upper plot compares the maximum absolute activation across five prefix tokens with the median of the per-patch channel peaks. At block 7, Norm 1 these values are **607.4** and **14.4**.
- The lower plot uses a simple symmetric INT16 proxy. For each layer and image, center each token over channels, square the values, then use the maximum square over all tokens divided by 32,767 as the step. Count patch elements at or below half a step. Repeat after scaling each token. Each point is a median across frames.
- At block 7, Norm 1 the fraction rounding to zero fell from **95.5% to 5.9%**. The median across 24 layers fell from **75.5% to 9.1%**. This estimates how range sharing can erase small values. The proxy has no access to the compiler's scales, fusions or BPU intermediate values.

## Why the transform works

For each token x, let `m = max(max(abs(x)), 1e-6)` and `y = x / m`. Its mean scales by 1/m and its variance by 1/m². The [rewrite](../bpu/export.py) applies the original affine parameters to

```text
(y − mean(y)) / sqrt(var(y) + epsilon / m²)
```

This preserves the original real-valued expression even near constant tokens. The largest per-frame `max|new − original| / max|original|` for **FP32 inverse depth** was **9.61 × 10⁻⁶**. Independently, the already compiled INT16 HBM measured **2.345%** median depth deviation from FP32 on 48 frames. That hardware run did not include an unmodified INT16 baseline.

## Reproduce

Prepare the [RGB inputs](benchmark.md) and an upstream checkpoint on the host. To redraw the chart alone, use `docs/results/layernorm.json` as the plot input.

```bash
python bpu/layernorm_study.py --upstream "$DP2_SRC" --checkpoint "$DP2_CKPT" \
  --images out/tum/data/rgb --out out/tum/layernorm.json
python -m pip install 'matplotlib>=3.6'
python bpu/plot_layernorm.py out/tum/layernorm.json --out out/tum/layernorm.png
```

The [OE configuration](../bpu/config.yaml.in) requests INT16 with FP32 model output on nash-m. Use separate calibration scenes and check depth after compiling the [HBM](../bpu/README.md).
