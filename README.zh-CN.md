![Depth Pro 2-S · Jetson Orin Nano · TensorRT FP16 与 INT8](docs/banner.svg)

<p align="center">
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml?query=branch%3Adev%2Ftensorrt"><img src="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml/badge.svg?branch=dev%2Ftensorrt" alt="dev/tensorrt host tests"></a>
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/releases/latest"><img src="https://img.shields.io/github/v/release/Guosheng-Ye/DepthPro2-Edge?color=087b69" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Guosheng-Ye/DepthPro2-Edge?color=385783" alt="Source license"></a>
  <a href="https://guosheng-ye.github.io/DepthPro2-Edge/"><img src="https://img.shields.io/badge/Pages-Depth%20demo-5368bf" alt="Interactive depth demo"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b> &nbsp; | &nbsp;
  <a href="tensorrt/README.md">完整部署</a> · <a href="#快速开始">快速开始</a> · <a href="#相机与视频">相机与视频</a> ·
  <a href="docs/benchmark.zh-CN.md">公开评测</a> · <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/issues/new/choose">反馈问题</a>
</p>

# 在 Jetson Orin Nano 上运行 Depth Pro 2-S

使用 C++17 和 TensorRT 从相机、RTSP、图片或视频估计米制深度。支持 FP16 混合精度和 FC1 选层 INT8 量化。

[**下载 depthpro2-tensorrt.zip**](https://github.com/Guosheng-Ye/DepthPro2-Edge/releases/download/v0.2.0/depthpro2-tensorrt.zip) · **当前分支** `dev/tensorrt` · [切换到 `dev/bpu`](https://github.com/Guosheng-Ye/DepthPro2-Edge/tree/dev/bpu) · [交互演示](https://guosheng-ye.github.io/DepthPro2-Edge/) · [v0.2.0 版本说明](docs/releases/v0.2.0.md)

## 公开评测

![RGB、Kinect 与 FP32、HBM 仿真和 Jetson 实机预测](docs/figures/desk.png)

TUM RGB-D · fr3/cabinet 48 帧校准 · fr1/desk 48 帧评测 · 320 × 512

| 模型与环境 | AbsRel ↓ | RMSE（米）↓ | 相对 FP32 偏差 ↓ |
|---|---:|---:|---:|
| PyTorch FP32 | 0.13973 | 0.21393 | — |
| **Orin Nano · FP16** | **0.14015** | **0.21424** | **0.098%** |
| Orin Nano · INT8 FC1 10 + 11 | 0.14019 | 0.21515 | 0.185% |
| Orin Nano · INT8 FC1 0–11 | 0.14180 | 0.21824 | 0.874% |

实机使用 Orin Nano 8GB、JetPack 6.2.1、TensorRT 10.3。建议先跑 FP16，再对照 INT8。 [**复现与评分**](docs/benchmark.zh-CN.md) · [量化分析](docs/quantization.zh-CN.md)

图像来自 Sturm 等人的 [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)），经裁剪、缩放和深度着色。灰色表示 Kinect 缺测。

## 快速开始

开发机和 Jetson 都解压上方的 `depthpro2-tensorrt.zip`。目标板解压在用户主目录。两端命令从各自的 `depthpro2-tensorrt/` 执行。已有可在该板运行的 `models/dp2s_float.engine` 时，从第 3 步开始，跳过 `dp2_build`。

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

一次导出浮点图、选层 INT8 和全部 FC1 INT8 图。仅需 FP16 时将 `--keep 10 11` 改为 `--float-only` 并只复制 `dp2s_float.onnx`。

```bash
python tensorrt/export_fc1.py --calib out/cal320 --out out/trt320 --keep 10 11
```

将以下两条命令中的 `jetson` 换成板端 SSH 别名或 `用户名@地址`。

```bash
ssh jetson 'mkdir -p ~/depthpro2-tensorrt/models'
scp out/trt320/dp2s_float.onnx jetson:depthpro2-tensorrt/models/
```

如果也导出了 INT8 图，再复制两个文件。

```bash
scp out/trt320/dp2s_selective.onnx out/trt320/dp2s_fc1_qdq.onnx jetson:depthpro2-tensorrt/models/
```

### 3. Jetson 编译与首帧推理

板端准备 CMake 3.18+、C++17、OpenCV 4 和 yaml-cpp 开发库，以及 TensorRT、ONNX Parser、CUDA 和 nvcc。每个引擎首次构建约 3–4 分钟，等到 `Saved` 再运行。

```bash
cmake -S tensorrt -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build -j1
./build/dp2_build models/dp2s_float.onnx models/dp2s_float.engine
./build/dp2_run --demo
```

默认加载 `models/dp2s_float.engine`，合成一帧并写入 `out/demo/000000_mm.png`（16 位毫米深度）和 `out/demo/000000_color.png`（预览）。

**可选 INT8**。分别构建第 10、11 块和全部 12 块的 FC1 引擎。

```bash
./build/dp2_build models/dp2s_selective.onnx models/dp2s_selective.engine
./build/dp2_build models/dp2s_fc1_qdq.onnx models/dp2s_fc1_qdq.engine
```

### 4. 换用图片或评测公开序列

把自己的已校正图片放到项目根目录。将 `420` 替换为该图片宽度下的水平焦距（像素）。自定义模型路径写在图片前。

```bash
./build/dp2_run image.png --fx=420 --crop --out=out/pred
```

如果已构建选层 INT8 引擎，可用同一张图片对比。

```bash
./build/dp2_run models/dp2s_selective.engine image.png --fx=420 --crop --out=out/int8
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

Orin Nano 已实测合成实时流、RTSP 取流、RTP/JPEG 推流和图片视频读写。USB 和 CSI 相机采集尚未实测。[部署记录](tensorrt/README.md)

## 历史板端性能

以下性能和分段误差来自另一次使用非公开数据的测试。

| 320 × 512 引擎 | 大小 | 单路吞吐 | 0.3–2 m | 2–6 m | 6–20 m |
|---|---:|---:|---:|---:|---:|
| **FP16 混合精度** | 50.41 MiB | **62.73 FPS** | **0.317%** | **1.151%** | **2.284%** |
| FC1 INT8 · 第 10、11 块 | 49.57 MiB | 62.52 FPS | 0.349% | 1.426% | 2.757% |
| FC1 INT8 · 全部 12 块 | 44.82 MiB | 59.37 FPS | 2.797% | 10.660% | 21.930% |

实测平台为 Orin Nano 8GB、JetPack 6.2.1、TensorRT 10.3、CUDA 12.6，使用 MAXN_SUPER。单路吞吐取三轮交替测试的中位数，每轮预热 30 帧、计时 300 帧，重复使用一张解码校正好的图。测试期间有其他视觉任务运行。

在选层后新增的 48 帧上，缩小 INT8 范围使 2–6 m 段误差由 10.66% 降至 1.43%，相对 FP16 没有稳定加速。百分比衡量同分辨率下相对 PyTorch FP32 的转换偏差。

## 如何选择 INT8 层

![INT8 选层分析](docs/figures/sensitivity.png)

使用公开校准集，在 8 帧 ONNX Runtime CPU 实验中，量化全部 12 块和只量化第 10、11 块的中位偏差分别为 **0.844%** 和 **0.089%**。两套校准数据上，单独量化时偏差最小的都是第 10、11 块。[查看选层方法及其与 Jetson 实测的区别](docs/quantization.zh-CN.md)。

本仓库自有代码采用 [Apache-2.0](LICENSE)。本项目基于 [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2)。上游模型及衍生物仅限非商业研究。[许可说明](NOTICE.md) · [贡献指南](CONTRIBUTING.md)
