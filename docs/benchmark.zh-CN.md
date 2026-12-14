# 公开数据评测

[English](benchmark.md) · [返回部署](../README.zh-CN.md) · [完整结果](results/tum.json)

**校准和评测使用独立场景。** 用 fr3/cabinet 的 48 帧重新构建模型，再用 fr1/desk 的 48 对 RGB 与配准深度评测。INT16 结果来自新 HBM 的 OE x86 仿真，TensorRT 结果来自 Orin Nano 8GB 实机。

![第 14 帧的原图、配准深度和四种预测](figures/desk.png)

图中第 14 号样本来自 Sturm 等人的 [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。原图经裁剪和缩放，深度共用 0.5–4.5 米色标，灰色表示缺测。色标范围只影响显示。[署名与时间戳](../NOTICE.md)

| 模型与执行环境 | AbsRel ↓ | RMSE（米）↓ | δ1 ↑ | 相对 FP32 中位偏差 ↓ |
|---|---:|---:|---:|---:|
| PyTorch FP32 | 0.13973 | 0.21393 | 86.50% | — |
| INT16 HBM · OE x86 SIM | 0.15375 | 0.24104 | 82.02% | 2.056% |
| Orin Nano · FP16 | 0.14015 | 0.21424 | 86.27% | 0.098% |
| Orin Nano · INT8 FC1 10 + 11 | 0.14019 | 0.21515 | 86.36% | 0.185% |
| Orin Nano · INT8 FC1 0–11 | 0.14180 | 0.21824 | 85.77% | 0.874% |

使用 0.3–5 米内的 6,555,667 个有效 Kinect 像素。先逐帧计算绝对相对误差的平均值、均方根误差和深度比在 1/1.25 至 1.25 之间的比例 δ1，再对帧等权平均。非正逆深度按零米计入。末列另选 FP32 深度在 0.3–5 米的像素，逐帧取 `abs(Z / Z_FP32 − 1)` 中位数，再取跨帧中位数。未拟合尺度或做地面校正。

结果只覆盖一个室内序列，不能推断 6–20 米精度或实机速度。[历史结果](results/tum-legacy.json)沿用 71 张非公开校准图和实机模型，S100P 实测偏差为 2.345%。校准和执行环境均有变化，两次差异不能单独归因于算法。

## 1. 开发机准备评测帧

先按[快速开始](../README.zh-CN.md#快速开始)使用公开校准集构建模型。[准备脚本](../research/prepare_tum.sh)会下载另一段序列，也可预先放好 `out/tum/desk.tgz`。仅需运行一次。

```bash
source common/activate.sh
bash research/prepare_tum.sh evaluation
```

采样保留 10 ms 内互为最近邻的配对，等间隔抽取 48 对，时间差中位数 7.1325 ms，最大 9.980 ms。裁取原图第 40–439 行，RGB 用区域插值，深度用精确最近邻。原图焦距 525 px 按 512/640 缩为 420 px。深度原值除以 5000 得到米，零为缺测。`out/tum/data/pairs.json` 记录时间戳，`out/tum/fp32` 保留原始 PyTorch 参考输出。

## 2. 在 Jetson 上评测

在开发机上把 `jetson` 换成自己的 SSH 目标，只需发送 RGB 目录。以下命令假定板端已在用户主目录解压源码包。

```bash
ssh jetson 'mkdir -p ~/depthpro2-tensorrt/out/tum/data'
scp -r out/tum/data/rgb jetson:depthpro2-tensorrt/out/tum/data/
```

在板端项目根目录执行。

```bash
./build/dp2_run out/tum/data/rgb --fx=420 --warmup=2 --inverse-out=out/tum/pred/float
```

**可选 INT8**。按首页构建相应引擎后运行。层检查器可核对采用 INT8 输入和权重的矩阵乘法。

```bash
./build/dp2_run models/dp2s_selective.engine out/tum/data/rgb --fx=420 --warmup=2 --inverse-out=out/tum/pred/selective --layers=selective.json
./build/dp2_run models/dp2s_fc1_qdq.engine out/tum/data/rgb --fx=420 --warmup=2 --inverse-out=out/tum/pred/fc1_qdq --layers=fc1_qdq.json
```

回到开发机取回预测并评分。每个目录应包含 `000000.bin` 到 `000047.bin`，每份为 320×512 小端 float32 逆深度。

```bash
mkdir -p out/tum/pred
scp -r jetson:depthpro2-tensorrt/out/tum/pred/. out/tum/pred/
python research/score.py out/tum/data out/tum/fp32 out/tum/pred/float --out out/tum/float.json
```

有全部三个引擎的输出时，可以合并评分。

```bash
python research/score.py out/tum/data out/tum/fp32 out/tum/pred/float out/tum/pred/selective out/tum/pred/fc1_qdq --out out/tum/scores.json
```

## 3. 开发机绘图

[绘图脚本](../research/plot.py)会自动读取当前帧可用的预测。`bpu` 专用于板端，`hbm` 专用于仿真。也可追加 `--models float` 指定一组结果。

```bash
python -m pip install 'matplotlib>=3.6'
python research/plot.py out/tum/data out/tum/fp32 out/tum/pred --frame 14 --out out/tum/desk.png
```
