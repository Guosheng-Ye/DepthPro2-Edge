# 公开 RGB-D 评测

[English](benchmark.md) · [返回部署说明](../README.zh-CN.md) · [原始统计 JSON](results/tum.json)

用同一组 **48 对 RGB 和深度帧**评测原始 PyTorch FP32 与四种板端模型，输入为 320 × 512。只量化第 10、11 块的 FC1，比量化全部 12 块更接近 FP32。两种方案相对传感器的误差在这个场景中很接近。

![第 14 号样本的 RGB、配准深度和四种预测](figures/desk.png)

图中样本来自 Sturm 等人的 [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。原图经过裁剪、缩放，深度统一用 0.5–4.5 m 色标显示，灰色表示缺测。色标范围只影响显示。[时间戳与署名](../NOTICE.md)

## 结果怎么读

| 模型 | AbsRel ↓ | RMSE（米）↓ | δ1 ↑ | 相对 FP32 中位偏差 ↓ |
|---|---:|---:|---:|---:|
| PyTorch FP32 | 0.1397 | 0.2139 | 86.50% | — |
| RDK S100P · INT16 | 0.1668 | 0.2506 | 77.33% | 2.345% |
| Orin Nano · FP16 | 0.1401 | 0.2142 | 86.27% | 0.098% |
| Orin Nano · INT8 FC1 10 + 11 | 0.1404 | 0.2145 | 86.28% | 0.206% |
| Orin Nano · INT8 FC1 0–11 | 0.1403 | 0.2143 | 86.39% | 0.731% |

- **以 Kinect 为参考**。所有模型共用传感器深度在 0.3–5 米内的 6,555,667 个像素。对预测 Z 和传感器深度 D，分别计算 `|Z − D| / D` 的平均值、以米为单位的均方根误差，以及满足 `D / 1.25 < Z < 1.25 × D` 的像素比例 δ1。先逐帧统计，再对帧等权平均。非正逆深度按零米计入误差，本次未出现这种情况。
- **以 FP32 为参考**。单独选取 FP32 深度 F 在 0.3–5 米内的像素，逐帧计算 `|Z / F − 1|` 的中位数，再取跨帧中位数。这项偏差同时包含计算图改写、数值精度和运行时差异，不依赖传感器覆盖率。
- **适用范围**。本次只有一个室内序列，相邻帧相关，传感器存在缺测与时间差。未拟合尺度、用地面纠偏或截断预测值。两端均重新编译 C++ 程序，复用此前由 71 张非公开样本校准的 320 × 512 模型。公开输入和评分方法可复现，换校准集会影响数值。文件推理未测试实时摄像头吞吐。

## 1. 开发机准备数据

按[环境说明](../common/README.md)设置上游代码和权重路径，使用 OpenCV 4.5.1 或更新版本。输出到新目录，可用 [fr3/cabinet](../common/README.md#公开校准样例) 单独校准。

```bash
mkdir -p out/tum
curl -fL https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz \
  -o out/tum/desk.tgz
python research/tum.py out/tum/desk.tgz out/tum/data --count 48
python common/prepare.py --images out/tum/data/rgb --out out/tum/fp32 --reference
```

[采样脚本](../research/tum.py)保留时间戳互为最近邻且相差不超过 10 毫秒的 RGB 和深度帧，按时间排序后等间隔选出 48 对。时间差中位数 7.1325 毫秒，最大 9.980 毫秒。原始文件名保存在 `out/tum/data/pairs.json`。

保留原始配准关系，将两路 640 × 480 图像同时裁取第 40–439 行（从 0 起），再缩放为 512 × 320。RGB 使用区域插值，深度使用精确最近邻。按 [TUM 文件格式说明](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)，默认焦距 525 像素按宽度乘以 512/640，得到 420 像素。16 位深度值除以 5000 得到米，零表示缺测。

## 2. 板端运行

按[当前分支说明](../README.zh-CN.md)编译程序、准备模型。数据只需复制 `out/tum/data/rgb` 到板端相同相对路径。按设备选择对应命令。

**RDK S100P**

```bash
./build/dp2_run out/tum/data/rgb --fx=420 --warmup=2 --inverse-out=out/tum/pred/bpu
```

**Orin Nano** · 在板端用 `dp2_build` 将三份 ONNX 分别编译成同名引擎。选层引擎量化第 10、11 块的 FC1。每种引擎可以单独运行。

```bash
./build/dp2_run models/dp2s_float.engine out/tum/data/rgb \
  --fx=420 --warmup=2 --inverse-out=out/tum/pred/float
```

```bash
./build/dp2_run models/dp2s_selective.engine out/tum/data/rgb \
  --fx=420 --warmup=2 --inverse-out=out/tum/pred/selective
```

```bash
./build/dp2_run models/dp2s_fc1_qdq.engine out/tum/data/rgb \
  --fx=420 --warmup=2 --inverse-out=out/tum/pred/fc1_qdq
```

将每个输出目录传回开发机的 `out/tum/pred/`。每组包含 `000000.bin` 至 `000047.bin`，每份文件是 320 × 512 小端 float32 原始逆深度。[评分脚本](../research/score.py)将正逆深度换算为 `Z = 420 / (512 × inverse_depth)`。

## 3. 开发机评分和绘图

只测一个模型时，可把下方包含花括号的路径替换为单个目录，例如 `out/tum/pred/float`。脚本自动加入 FP32 一行。

```bash
python research/score.py out/tum/data out/tum/fp32 \
  out/tum/pred/{bpu,float,selective,fc1_qdq} --out out/tum/scores.json
```

[绘图脚本](../research/plot.py)需要 `bpu`、`float`、`selective` 三个结果目录。第 14 号样本便于观察桌沿和显示器轮廓，表格统计包含全部 48 帧。

```bash
python -m pip install 'matplotlib>=3.6'
python research/plot.py out/tum/data out/tum/fp32 out/tum/pred --frame 14 --out out/tum/desk.png
```
