# S100P 上的 LayerNorm 量化分析

[English](quantization.md) · [导出源码](../bpu/export.py) · [逐层数据](results/layernorm.json)

早期实验的余弦相似度达到 0.996，深度尺度却明显偏移。举例来说，把整张图的逆深度乘以 2，余弦相似度仍等于 1，但预测距离会减半。因此需要直接检查深度值。

![逐层 token 幅值和模拟 INT16 舍入比例](figures/layernorm.png)

## 哪些数值容易消失

[实验程序](../bpu/layernorm_study.py)在[公开序列](benchmark.zh-CN.md)中从第 0 帧开始每隔 6 帧取 1 帧，共 8 帧，记录 12 个编码块中两个 LayerNorm 的输入。横轴为从 0 开始的块编号，每块从左向右依次是 Norm 1、Norm 2。

- 上图比较 5 个前缀 token 的绝对值最大值和各图像 token 通道峰值的中位数。第 7 块 Norm 1 的两项数值分别为 **607.4** 和 **14.4**。
- 下图模拟对称 INT16。每帧每层先沿通道对各 token 去均值，再平方。用整个张量的最大平方值除以 32,767 得到步长，统计图像 token 中不超过半个步长的元素占比。按 token 缩放后重算。图上每个值都是跨帧中位数。
- 第 7 块 Norm 1 的舍零比例从 **95.5% 降至 5.9%**。24 层的中位数从 **75.5% 降至 9.1%**。该模拟用于解释共享步长造成的精度损失，没有读取编译器的量化参数、融合策略或 BPU 中间值。

## 为什么可以缩放

对每个 token 取 `m = max(max(abs(x)), 1e-6)`，令 `y = x / m`。均值变为原来的 1/m，方差变为原来的 1/m²。[改写后](../bpu/export.py)先计算下式，再使用原来的仿射参数。

```text
(y − mean(y)) / sqrt(var(y) + epsilon / m²)
```

同步调整 epsilon 后，实数域表达式保持等价，近常数输入也适用。对 8 帧 **FP32 逆深度**逐帧计算 `max|改写后 − 原始| / max|原始|`，最大值为 **9.61 × 10⁻⁶**。另一次实机测试使用已编译的 INT16 HBM，48 帧相对 FP32 的深度中位偏差为 **2.345%**。这次未在板端对照未改写的 INT16 模型。

## 复现

在开发机准备[公开 RGB 帧](benchmark.zh-CN.md)和上游权重。只重绘图表时，可直接将绘图输入换为 `docs/results/layernorm.json`。

```bash
python bpu/layernorm_study.py --upstream "$DP2_SRC" --checkpoint "$DP2_CKPT" \
  --images out/tum/data/rgb --out out/tum/layernorm.json
python -m pip install 'matplotlib>=3.6'
python bpu/plot_layernorm.py out/tum/layernorm.json --out out/tum/layernorm.png
```

[OE 配置](../bpu/config.yaml.in)指定 nash-m、INT16 和 FP32 模型输出。使用独立场景校准，在完成 [HBM 编译](../bpu/README.md)后复查实际深度。
