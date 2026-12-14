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

**当前分支** `dev/tensorrt` · [切换到 `dev/bpu`](https://github.com/Guosheng-Ye/DepthPro2-Edge/tree/dev/bpu) · [交互演示](https://guosheng-ye.github.io/DepthPro2-Edge/) · [v0.1.2 版本说明](docs/releases/v0.1.2.md)

## 公开样本对比

![同一帧 RGB、Kinect 配准深度、原始 FP32 与三种板端输出](docs/figures/desk.png)

[**48 帧评测结果与复现步骤**](docs/benchmark.zh-CN.md) · [INT8 选层分析](docs/quantization.zh-CN.md)

样本来自 Sturm 等人的 [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) fr1/desk，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。图像经裁剪和缩放，深度图使用相同色标，灰色表示 Kinect 缺测。

以传感器为参考，Jetson FP16 和两层 INT8 的平均绝对相对误差（AbsRel）分别为 **0.1401** 和 **0.1404**。两者相对 FP32 的中位偏差为 **0.098%** 和 **0.206%**。

## 性能与分段偏差

以下性能和分段误差来自另一次使用非公开数据的测试。

| 320 × 512 引擎 | 大小 | 单路吞吐 | 0.3–2 m | 2–6 m | 6–20 m |
|---|---:|---:|---:|---:|---:|
| **FP16 混合精度** | 50.41 MiB | **62.73 FPS** | **0.317%** | **1.151%** | **2.284%** |
| FC1 INT8 · 第 10、11 块 | 49.57 MiB | 62.52 FPS | 0.349% | 1.426% | 2.757% |
| FC1 INT8 · 全部 12 块 | 44.82 MiB | 59.37 FPS | 2.797% | 10.660% | 21.930% |

实测平台为 Orin Nano 8GB、JetPack 6.2.1、TensorRT 10.3、CUDA 12.6，使用 MAXN_SUPER。单路吞吐取三轮交替测试的中位数，每轮预热 30 帧、计时 300 帧，重复使用一张解码校正好的图。测试期间有其他视觉任务运行。

在选层后新增的 48 帧上，缩小 INT8 范围使 2–6 m 段误差由 10.66% 降至 1.43%，相对 FP16 没有稳定加速。百分比衡量同分辨率下相对 PyTorch FP32 的转换偏差。

## 快速开始

从仓库或解压后的根目录执行。已有板端模型时，直接跳到第 2 步。源码包不含权重或 SDK。

### 1. 开发机导出

按[环境说明](common/README.md#在开发机准备数据)准备上游源码、权重和 Python 环境。把校正后的 16∶10 图片放到 `data/calibration/`。也可以使用[公开校准集](common/README.md#公开校准样例)，生成 `out/cal320/` 后跳过下面第一条命令。

```bash
python common/prepare.py --images data/calibration --out out/cal320
```

**导出模型**

```bash
python tensorrt/export_fc1.py --calib out/cal320 --out out/trt320 --keep 10 11
```

`out/trt320/` 下会生成 FP16 构建用的浮点图、12 层 FC1 量化图和选层 INT8 图。仅需浮点图时将 `--keep 10 11` 换成 `--float-only`。[选层说明](tensorrt/README.md)

### 2. 在 Jetson 上编译

准备 TensorRT、ONNX Parser、CUDA、nvcc、OpenCV 4 和 yaml-cpp 开发库。把 `out/trt320/dp2s_float.onnx` 复制到板端的 `models/`。已有本机引擎时，跳过引擎构建命令。

```bash
cmake -S tensorrt -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build -j1
```

**构建 FP16 引擎**

```bash
./build/dp2_build models/dp2s_float.onnx models/dp2s_float.engine
```

### 3. 运行第一帧

程序默认加载 `models/dp2s_float.engine`。用内置合成图检查模型加载、推理和写图。

```bash
./build/dp2_run --demo
```

在 `out/demo/` 查看 `000000_mm.png`（16 位毫米深度图）和 `000000_color.png`（伪彩预览）。

**换用自己的图片**

将 `image.png` 放在根目录，把 `420` 换成该已校正图片宽度下的水平焦距（像素）。

```bash
./build/dp2_run image.png --fx=420 --crop --out=out/pred
```

**切换到选层 INT8**

把 `dp2s_selective.onnx` 复制到 `models/`，然后指定要使用的引擎。

```bash
./build/dp2_build models/dp2s_selective.onnx models/dp2s_selective.engine
./build/dp2_run models/dp2s_selective.engine image.png --fx=420 --crop --out=out/int8
```

## 相机与视频

按场景选一条命令。把 `cam.yaml` 换成对应相机的标定文件。`--crop` 在输入和模型宽高比不同时居中裁剪并更新内参。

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

## 如何选择 INT8 层

![INT8 选层分析](docs/figures/sensitivity.png)

使用公开校准集，在 8 帧 ONNX Runtime CPU 实验中，量化全部 12 块和只量化第 10、11 块的中位偏差分别为 **0.844%** 和 **0.089%**。两套校准数据上，单独量化时偏差最小的都是第 10、11 块。[查看选层方法及其与 Jetson 实测的区别](docs/quantization.zh-CN.md)。

本仓库自有代码采用 [Apache-2.0](LICENSE)。本项目基于 [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2)。上游模型及衍生物仅限非商业研究。[许可说明](NOTICE.md) · [贡献指南](CONTRIBUTING.md)
