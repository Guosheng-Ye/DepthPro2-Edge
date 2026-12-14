![Depth Pro 2-S · RDK S100P · BPU INT16](docs/banner.svg)

<p align="center">
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml?query=branch%3Adev%2Fbpu"><img src="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml/badge.svg?branch=dev%2Fbpu" alt="dev/bpu host tests"></a>
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/releases/latest"><img src="https://img.shields.io/github/v/release/Guosheng-Ye/DepthPro2-Edge?color=087b69" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Guosheng-Ye/DepthPro2-Edge?color=385783" alt="Source license"></a>
  <a href="https://guosheng-ye.github.io/DepthPro2-Edge/"><img src="https://img.shields.io/badge/Pages-Depth%20demo-5368bf" alt="Interactive depth demo"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b> &nbsp; | &nbsp;
  <a href="bpu/README.md">完整部署</a> · <a href="#快速开始">快速开始</a> · <a href="#相机与视频">相机与视频</a> ·
  <a href="docs/benchmark.zh-CN.md">公开评测</a> · <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/issues/new/choose">反馈问题</a>
</p>

# 在 RDK S100P 上运行 Depth Pro 2-S

使用 C++17 从相机、RTSP、图片或视频估计米制深度。开发机用 OpenExplorer 编译 INT16 模型，S100P 通过 DNN/UCP 调用 BPU 推理。

[**下载 depthpro2-bpu.zip**](https://github.com/Guosheng-Ye/DepthPro2-Edge/releases/download/v0.2.0/depthpro2-bpu.zip) · **当前分支** `dev/bpu` · [切换到 `dev/tensorrt`](https://github.com/Guosheng-Ye/DepthPro2-Edge/tree/dev/tensorrt) · [交互演示](https://guosheng-ye.github.io/DepthPro2-Edge/) · [v0.2.0 版本说明](docs/releases/v0.2.0.md)

## 公开评测

![RGB、Kinect 与 FP32、HBM 仿真和 Jetson 实机预测](docs/figures/desk.png)

TUM RGB-D · fr3/cabinet 48 帧校准 · fr1/desk 48 帧评测 · 320 × 512

| 模型与环境 | AbsRel ↓ | RMSE（米）↓ | 相对 FP32 偏差 ↓ |
|---|---:|---:|---:|
| PyTorch FP32 | 0.13973 | 0.21393 | — |
| **INT16 HBM · OE x86 仿真** | **0.15375** | **0.24104** | **2.056%** |

本次用编译后的 HBM 离线推理。S100P 的历史板端性能单独列在下方。 [**复现与评分**](docs/benchmark.zh-CN.md) · [量化分析](docs/quantization.zh-CN.md)

图像来自 Sturm 等人的 [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)），经裁剪、缩放和深度着色。灰色表示 Kinect 缺测。

## 快速开始

开发机和 S100P 都解压上方的 `depthpro2-bpu.zip`。目标板解压在用户主目录。两端命令从各自的 `depthpro2-bpu/` 执行。已有板端模型时，把它放到板端 `models/` 并跳到第 3 步。

### 1. 开发机准备环境和校准数据

Linux x86_64，Python 3.12、venv、Git、curl。先阅读 [Apple 模型许可](NOTICE.md)。第一条命令克隆上游并安装 CPU 版 PyTorch，第三条从 Apple 下载约 97 MB 的 S 权重。最后一条准备公开校准集。使用自有图片时按[数据说明](common/README.md#在开发机准备数据)替换最后一条。

```bash
bash common/setup_cpu.sh
source common/activate.sh
curl -fL --retry 3 --retry-all-errors https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-s-bgcc6f8bg3.pt -o models/depthpro2-s-bgcc6f8bg3.pt
bash research/prepare_tum.sh calibration
```

看到 `Wrote 48 frames` 后进入下一步。新终端先运行 `source common/activate.sh`。

### 2. 开发机导出并传输模型

先安装 Docker 并取得 [OpenExplorer 3.7.0 S100/S600 CPU 镜像](bpu/README.md)。本次 320×512 编译约 73 分钟，容器上限 20 GiB。

```bash
python bpu/export.py --calib out/cal320 --out out/bpu320
bash bpu/compile.sh out/bpu320
```

等到 `The hb_compile completes running.` 再复制 HBM。没有板卡时可以直接进行 [HBM 离线仿真](docs/benchmark.zh-CN.md)。

将以下两条命令中的 `s100p` 换成板端 SSH 别名或 `用户名@地址`。

```bash
ssh s100p 'mkdir -p ~/depthpro2-bpu/models'
scp out/bpu320/bpu_model_output/depthpro2-s_320x512_int16_nashm.hbm s100p:depthpro2-bpu/models/
```

### 3. S100P 编译与首帧推理

板端准备 CMake 3.18+、C++17、OpenCV 4 和 yaml-cpp 开发库，以及 Hobot DNN/UCP。

```bash
cmake -S bpu -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
./build/dp2_run --demo
```

默认加载 `models/depthpro2-s_320x512_int16_nashm.hbm`，合成一帧并写入 `out/demo/000000_mm.png`（16 位毫米深度）和 `out/demo/000000_color.png`（预览）。

### 4. 换用图片或评测公开序列

把自己的已校正图片放到项目根目录。将 `420` 替换为该图片宽度下的水平焦距（像素）。自定义模型路径写在图片前。

```bash
./build/dp2_run image.png --fx=420 --crop --out=out/pred
```

如需切换 HBM，请把下面的 custom.hbm 换成实际文件名。

```bash
./build/dp2_run models/custom.hbm image.png --fx=420 --crop --out=out/custom
```

**没有自己的图片**可按[单平台评测](docs/benchmark.zh-CN.md)准备独立的 fr1/desk 序列，生成参考深度、评分和对比图。

按评测文档把 RGB 文件夹传到板端后，可直接用第 14 号公开样本检查输出。

```bash
./build/dp2_run out/tum/data/rgb/000014.png --fx=420 --out=out/desk14
```

## 相机与视频

按场景选一条命令。把 `cam.yaml` 换成对应相机的标定文件。`--crop` 在输入和模型宽高比不同时居中裁剪并更新内参。

**合成实时流录制**，需要启用 GStreamer 的 OpenCV。

```bash
./build/dp2_run 'gst:videotestsrc is-live=true ! video/x-raw,format=BGR,width=512,height=320,framerate=12/1 ! appsink max-buffers=1 drop=true sync=false' --fx=320 --frames=12 --video-out=out/test.mp4
```

**USB 相机抓拍一帧**

```bash
./build/dp2_run 0 --camera=cam.yaml --crop --frames=1 --out=out/snapshot
```

**本地视频转深度视频**

```bash
./build/dp2_run input.mp4 --camera=cam.yaml --crop --video-out=out/depth.mp4
```

**RTSP 录制 300 帧，请替换示例地址**

```bash
./build/dp2_run 'rtsp://camera.example:554/live' --camera=cam.yaml --crop --frames=300 --video-out=out/live.mp4
```

[标定文件、图片目录与推流](common/README.md#相机与流媒体) · [评测与测速](common/README.md#板端运行)

S100P 已实测 HBM 推理和 PNG 输出。新增媒体接口和短命令已通过主机测试，待板端复测。[部署记录](bpu/README.md)

## 历史板端性能

以下性能和分段误差来自另一次使用非公开数据的测试。

| 输入高 × 宽 | 设备推理 | 0.3–2 m | 2–6 m | 6–20 m |
|---|---:|---:|---:|---:|
| **320 × 512** | **11.9 ms** | **1.4%** | **1.4%** | **4.6%** |
| 384 × 608 | 19.5 ms | 3.1% | 2.4% | 5.8% |

S100P 单线程设备推理，batch 1。320 × 512 使用 71 帧校准。百分比为 45 帧留出集相对同尺寸 PyTorch FP32 的分段绝对相对误差中位数。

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
