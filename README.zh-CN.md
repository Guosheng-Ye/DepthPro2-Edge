![Depth Pro 2-S · RDK S100P · BPU INT16](docs/banner.svg)

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b> &nbsp; | &nbsp;
  <a href="bpu/README.md">完整部署</a> · <a href="common/README.md">数据与评测</a> ·
  <a href="NOTICE.md">许可说明</a>
</p>

# 在 RDK S100P 上运行 Depth Pro 2-S

从单张 RGB 图像推理米制深度。开发机负责导出与 INT16 量化编译，板端通过 C++17 调用 DNN/UCP 加载 HBM。没有摄像头时，可以生成合成图，检查从模型加载到毫米深度图写出的完整流程。

当前分支为 `codex/bpu`。使用 Jetson Orin Nano 时，在完整克隆中执行 `git switch codex/tensorrt`。

## 实测数据

| 输入高 × 宽 | 设备推理 | 0.3–2 m | 2–6 m | 6–20 m |
|---|---:|---:|---:|---:|
| **320 × 512** | **11.9 ms** | **1.4%** | **1.4%** | **4.6%** |
| 384 × 608 | 19.5 ms | 3.1% | 2.4% | 5.8% |

S100P 单线程设备推理，batch 1。320 × 512 使用 71 帧校准。百分比为 45 帧留出集相对同尺寸 PyTorch FP32 的分段绝对相对误差中位数。真实距离精度还需要独立真值。

## 快速开始

按[公共说明](common/README.md)安装开发机依赖、准备上游源码与本地权重，设置 `DP2_SRC` 和 `DP2_CKPT`。使用已校正的 16∶10 校准图，单独保留不同场景用于评测。

```bash
python common/prepare.py --upstream "$DP2_SRC" --images /path/to/calibration \
  --size 320x512 --out out/cal320
python bpu/export.py --upstream "$DP2_SRC" --checkpoint "$DP2_CKPT" \
  --calib out/cal320 --out out/bpu320
bash bpu/compile.sh out/bpu320
```

[编译脚本](bpu/compile.sh)使用已安装的 OE 3.7.0 Docker 镜像，容器内存上限为 20 GiB。将 `out/bpu320/bpu_model_output/` 中的 HBM 放入板端源码目录的 `models/`。板上需要 OpenCV 4、yaml-cpp 和 Hobot DNN/UCP 开发库。

```bash
cmake -S bpu -B build-bpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-bpu -j1
RUN=build-bpu/dp2_run
MODEL=models/depthpro2-s_320x512_int16_nashm.hbm
bash bpu/smoke.sh "$RUN" "$MODEL"
```

[自测脚本](bpu/smoke.sh)会生成临时 BMP，检查毫米深度图与伪彩图，并清理合成数据。自有图片、视频、焦距设置和量化偏差复测见[板端运行说明](common/README.md)。

## 为什么改写 LayerNorm

早期实验的余弦相似度达到 0.996，但深度整体尺度仍有明显漂移。前缀 token 幅值大，平方后会挤占 INT16 的有效范围。[导出器](bpu/export.py)将编码器 24 个 LayerNorm 的输入按 token 缩放，保持仿射参数不变。

```text
m = max(max(abs(x)), 1e-6)
y = x / m
LN(x, epsilon) = LN(y, epsilon / m²)
```

导出时会打印第一帧在浮点改写前后的差异。可运行[无需权重的测试](docs/guide.md#local-tests)检查极小、常数及高幅值输入。详细配置和验证记录见 [BPU 工程说明](bpu/README.md)。

本项目基于 [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2)，不附带模型及 SDK。上游模型及衍生物仅限非商业研究。[许可说明](NOTICE.md) · [贡献指南](CONTRIBUTING.md)
