# Choosing FC1 layers for INT8 on Orin Nano

[简体中文](quantization.zh-CN.md) · [Export](../tensorrt/export_fc1.py) · [FC1 selector](../tensorrt/select_fc1.py) · [Measurements](results/sensitivity.json)

**Start with FP16 mixed precision.** If your goal is to study INT8, use encoder blocks 10 and 11 as a starting point. They produced the smallest individual depth changes on this sample. Neither tested INT8 engine consistently outperformed FP16 in [single-stream speed](../README.md#results).

![ONNX Runtime CPU measurements with one FC1 quantized and one FC1 restored](figures/sensitivity.png)

## Read the two sweeps

The [study](../tensorrt/sensitivity.py) uses ONNX Runtime 1.22.0 CPU with identical calibrated scales for every graph. It takes frames 0, 6, …, 42 from the [public sequence](benchmark.md). The last two blocks are teal. Each panel uses its own vertical scale. Lower means closer to PyTorch FP32.

| FC1 block | Only this FC1 quantized | All except this FC1 quantized |
|---|---:|---:|
| 2 | 0.173% | 0.485% |
| 3 | 0.562% | 0.500% |
| 10 | 0.068% | 1.082% |
| 11 | 0.035% | 1.101% |

The dashed lines show the selected pair (**0.081%**) and all twelve (**1.110%**). Quantizing block 3 alone changed depth the most, but restoring block 2 from the all-INT8 FC1 set helped most. Errors interact across layers. The bars show complete model errors and cannot be added. These runs do not exhaust all layer combinations.

For each frame, compare inverse depths with `|ref / max(pred, 1e-9) − 1|` on positive FP32 references. The focal factor cancels in the depth ratio. Use the median over pixels and then the median of eight frames. This diagnostic includes all positive reference depths. The separate [48-frame TensorRT test](benchmark.md) uses a 0.3–5 m reference interval and actual Jetson engines. The selected pair measured **0.206%** versus **0.731%** for all twelve.

## How the graph changes

1. The [exporter](../tensorrt/export_fc1.py) estimates a residual divisor using the first four calibration frames in Q/DQ mode. It uses all frames in float-only mode. The [builder](../tensorrt/src/build.cpp) requests FP32 for the first attention score MatMul and Softmax to limit overflow.
2. For each FC1 input channel, measure activation peak A over calibration samples and weight peak W over output channels. Compute `s = sqrt(max(A, 1e-6) / max(W, 1e-6))`. Divide the preceding LayerNorm gain and bias by s and multiply the matching weight column by s. The FC1 product stays unchanged before rounding.
3. Insert signed INT8 quantize/dequantize pairs for activations (one scale per tensor) and weights (one per output channel). The selector bypasses both pairs on excluded FC1s while keeping folded scaling. Other operations can still use floating point.

## Reproduce

Use the full 12-block graph from the [quick start](../README.md#quick-start) and [prepare the paired PNG and FP32 files](benchmark.md). To redraw the plot alone use `docs/results/sensitivity.json` as input.

```bash
python -m pip install onnxruntime==1.22.0 'matplotlib>=3.6'
python tensorrt/sensitivity.py out/trt320/dp2s_fc1_qdq.onnx out/tum/fp32 \
  --out out/tum/sensitivity.json
python tensorrt/plot_sensitivity.py out/tum/sensitivity.json --out out/tum/sensitivity.png
python tensorrt/select_fc1.py out/trt320/dp2s_fc1_qdq.onnx \
  out/trt320/dp2s_selective.onnx --keep 10 11
```

Build on the Jetson, inspect with `--layers=layers.json`, then measure throughput and accuracy separately. Choose layers using development scenes and reserve separate scenes for the final evaluation.
