![Depth Pro 2-S · RDK S100P · BPU INT16](docs/banner.svg)

<p align="center">
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml?query=branch%3Adev%2Fbpu"><img src="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml/badge.svg?branch=dev%2Fbpu" alt="dev/bpu host tests"></a>
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/releases/latest"><img src="https://img.shields.io/github/v/release/Guosheng-Ye/DepthPro2-Edge?color=087b69" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Guosheng-Ye/DepthPro2-Edge?color=385783" alt="Source license"></a>
  <a href="https://guosheng-ye.github.io/DepthPro2-Edge/"><img src="https://img.shields.io/badge/Pages-Depth%20demo-5368bf" alt="Interactive depth demo"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b> &nbsp; | &nbsp;
  <a href="bpu/README.md">完整部署</a> · <a href="#相机与视频">相机与视频</a> ·
  <a href="docs/benchmark.zh-CN.md">公开评测</a> · <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/issues/new/choose">反馈问题</a>
</p>

# 在 RDK S100P 上运行 Depth Pro 2-S

使用 C++17 从相机、RTSP、图片或视频估计米制深度。开发机用 OpenExplorer 编译 INT16 模型，S100P 通过 DNN/UCP 调用 BPU 推理。

**当前分支** `dev/bpu` · [切换到 `dev/tensorrt`](https://github.com/Guosheng-Ye/DepthPro2-Edge/tree/dev/tensorrt) · [交互演示](https://guosheng-ye.github.io/DepthPro2-Edge/) · [v0.1.1 版本说明](docs/releases/v0.1.1.md)

## 公开样本对比

![同一帧 RGB、Kinect 配准深度、原始 FP32 与三种板端输出](docs/figures/desk.png)

[**48 帧评测结果与复现步骤**](docs/benchmark.zh-CN.md) · [LayerNorm 分析](docs/quantization.zh-CN.md)

样本来自 Sturm 等人的 [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) fr1/desk，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。图像经裁剪和缩放，深度图使用相同色标，灰色表示 Kinect 缺测。

以传感器为参考，S100P 的平均绝对相对误差（AbsRel）为 **0.1668**，PyTorch FP32 为 **0.1397**。S100P 相对 FP32 的中位偏差为 **2.345%**。

## 性能与分段偏差

以下性能和分段误差来自另一次使用非公开数据的测试。

| 输入高 × 宽 | 设备推理 | 0.3–2 m | 2–6 m | 6–20 m |
|---|---:|---:|---:|---:|
| **320 × 512** | **11.9 ms** | **1.4%** | **1.4%** | **4.6%** |
| 384 × 608 | 19.5 ms | 3.1% | 2.4% | 5.8% |

S100P 单线程设备推理，batch 1。320 × 512 使用 71 帧校准。百分比为 45 帧留出集相对同尺寸 PyTorch FP32 的分段绝对相对误差中位数。

## 快速开始

没有自有校准图时，先按[公开校准样例](common/README.md#公开校准样例)生成 `out/cal320`，再从下方的模型导出命令开始。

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

## 相机与视频

`dp2_run` 可同时保存深度图、录制视频和推流。以下示例使用当前分支编译的程序。请将标定文件和 `RTSP_URL` 换成自己的配置。

```bash
# USB 相机抓拍，写出毫米深度图和伪彩图
"$RUN" "$MODEL" 0 --camera=cam.yaml --crop --frames=1 --out=out/snapshot

# 网络相机或本地录像，输出伪彩深度视频
"$RUN" "$MODEL" "$RTSP_URL" --camera=network.yaml --crop --frames=300 --video-out=out/live.mp4
"$RUN" "$MODEL" input.mp4 --camera=cam.yaml --crop --video-out=out/depth.avi
```

`0` 等价于 `/dev/video0`。已校正画面使用 `--fx` 替代 `--camera`。宽高比不同时，`--crop` 会居中裁剪并调整内参。[查看标定示例、图片目录、GStreamer 取流和 `--stream-out` 推流](common/README.md#相机与流媒体)。

S100P 已完成 HBM 推理和 PNG 写出实测。本次新增的相机、录像和推流接口已通过主机测试，待在 S100P 复测。[部署与测试记录](bpu/README.md)

## 为什么改写 LayerNorm

早期实验的余弦相似度达到 0.996，但深度整体尺度仍有明显漂移。前缀 token 幅值大，平方后会挤占 INT16 的有效范围。[导出器](bpu/export.py)将编码器 24 个 LayerNorm 的输入按 token 缩放，保持仿射参数不变。

```text
m = max(max(abs(x)), 1e-6)
y = x / m
LN(x, epsilon) = LN(y, epsilon / m²)
```

导出时会打印第一帧在浮点改写前后的差异。可运行[无需权重的测试](docs/guide.md#local-tests)检查极小、常数及高幅值输入。详细配置和验证记录见 [BPU 工程说明](bpu/README.md)。

![LayerNorm 分析](docs/figures/layernorm.png)

在对称 INT16 模拟中，第 7 块第一个 LayerNorm 内，图像 token 去均值后平方的元素有 **95.5%** 舍入为零。按 token 缩放后降至 **5.9%**。[查看模拟假设与复现步骤](docs/quantization.zh-CN.md)。

本仓库自有代码采用 [Apache-2.0](LICENSE)。本项目基于 [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2)，不附带模型及 SDK。上游模型及衍生物仅限非商业研究。[许可说明](NOTICE.md) · [贡献指南](CONTRIBUTING.md)
