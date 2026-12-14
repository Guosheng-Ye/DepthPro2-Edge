# Orin Nano 的 FC1 INT8 选层实验

[English](quantization.md) · [导出器](../tensorrt/export_fc1.py) · [选层脚本](../tensorrt/select_fc1.py) · [逐层数据](results/sensitivity.json)

**部署优先使用 FP16 混合精度**。研究 INT8 时可先选编码器第 10、11 块。本次样本里，单独量化这两块各自的 FC1 时深度偏差最小。此前的[单路吞吐测试](../README.zh-CN.md)中，两种 INT8 引擎相对 FP16 都没有稳定加速。

![ONNX Runtime CPU 上的单层量化与单层恢复浮点实验](figures/sensitivity.png)

## 读懂两组实验

[实验脚本](../tensorrt/sensitivity.py)使用 ONNX Runtime 1.22.0 CPU，所有计算图复用由 [48 张公开 fr3/cabinet 图像](../common/README.md#公开校准样例)得到的校准参数。取[公开评测序列](benchmark.zh-CN.md)中的第 0、6、…、42 帧，共 8 帧。图中青绿色对应最后两个块，上下图纵轴范围不同。数值越低，深度越接近 PyTorch FP32。

| 块编号（从 0 起） | 只量化这一层 FC1 | 只把这一层 FC1 恢复为浮点 |
|---|---:|---:|
| 3 | 0.320% | 0.962% |
| 6 | 0.371% | 0.627% |
| 10 | 0.074% | 0.864% |
| 11 | 0.047% | 0.873% |

上图虚线代表同时量化第 10、11 块（**0.089%**），下图虚线代表 12 块都量化（**0.844%**）。单独量化第 6 块时偏差最大，从 12 块量化图中单独恢复第 6 块时改善也最大。单独恢复第 3 块反而使偏差增加。各层误差会相互影响，每根柱子代表整个模型的误差，不能相加。本次未穷举所有选层组合。

换成原来的 71 张非公开校准图，[同一组 CPU 实验](results/sensitivity_71.json)测得第 10、11 块一起量化时偏差 **0.081%**，12 块全部量化时 **1.110%**。单独量化偏差最小的仍是第 10、11 块，但恢复浮点后改善最大的变成了第 2 块。更换校准集后值得重新检查选层结果。

基于逆深度，在 FP32 参考值为正的像素上计算 `|ref / max(pred, 1e-9) − 1|`，同一焦距因子在深度比值中抵消。先取像素中位数，再取 8 帧中位数。这项诊断覆盖所有正参考值。[另一次 48 帧板端评测](benchmark.zh-CN.md)使用 48 帧公开校准图构建的 TensorRT 引擎和 0.3–5 米的参考范围。量化两层、十二层相对 FP32 的中位偏差分别为 **0.185%** 和 **0.874%**。[引擎层信息摘要](results/jetson-int8.json)显示三个引擎分别有 0、2、12 个 FC1 实际使用 INT8。

在导出和生成参考值前先执行 `source common/activate.sh`。在 Core Ultra 7 255H 和 PyTorch 2.15.0 CPU 版上，将导出和参考值计算从 4 线程换到 3 线程，12 层的 CPU 测试结果从 0.844% 变为 1.059%。ONNX Runtime 始终使用 4 线程。部署精度请在目标设备上复核。

## 计算图的改动

1. [导出器](../tensorrt/export_fc1.py)在 Q/DQ 模式用前 4 帧估计残差缩放因子，仅导出浮点图时使用全部校准帧。[构建器](../tensorrt/src/build.cpp)要求首块注意力分数的 MatMul 和 Softmax 使用 FP32，降低溢出风险。
2. 对 FC1 的每个输入通道，统计所有校准帧上的激活峰值 A，以及跨输出通道的权重峰值 W。取 `s = sqrt(max(A, 1e-6) / max(W, 1e-6))`，将前一个 LayerNorm 的增益和偏置除以 s，将 FC1 对应的权重列乘以 s。舍入前乘积保持不变。
3. 分别为激活和权重插入有符号 INT8 量化与反量化节点。激活逐张量取尺度，权重按输出通道取尺度。未选中 FC1 的两组量化节点都会被旁路，已折叠的缩放仍然保留。其他算子仍可使用浮点精度。

## 复现

先准备[公开校准集](../common/README.md#公开校准样例)，再按[快速开始](../README.zh-CN.md)生成完整 12 块量化图，准备[成对的 PNG 和 FP32 参考文件](benchmark.zh-CN.md)。只重绘图表时，可直接将绘图输入换为 `docs/results/sensitivity.json`。

```bash
source common/activate.sh
python -m pip install onnxruntime==1.22.0 'matplotlib>=3.6'
python tensorrt/sensitivity.py out/trt320/dp2s_fc1_qdq.onnx out/tum/fp32 \
  --out out/tum/sensitivity.json
python tensorrt/plot_sensitivity.py out/tum/sensitivity.json --out out/tum/sensitivity.png
python tensorrt/select_fc1.py out/trt320/dp2s_fc1_qdq.onnx \
  out/trt320/dp2s_selective.onnx --keep 10 11
```

在 Jetson 上构建引擎，用 `--layers=layers.json` 检查实际层信息，再分别测试速度和精度。调整选层使用开发场景，最终评测另留独立场景。
