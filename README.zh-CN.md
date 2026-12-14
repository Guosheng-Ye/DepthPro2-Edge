![Depth Pro 2-S · Jetson Orin Nano · TensorRT FP16 与 INT8](docs/banner.svg)

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b> &nbsp; | &nbsp;
  <a href="tensorrt/README.md">完整部署</a> · <a href="common/README.md">数据与评测</a> ·
  <a href="NOTICE.md">许可说明</a>
</p>

# 在 Jetson Orin Nano 上运行 Depth Pro 2-S

使用 TensorRT 和 C++17 推理单目米制深度，支持图像、视频、三路回放和按层选择 INT8。**建议从 FP16 混合精度开始**，再用同一批留出帧评估量化偏差。

当前分支为 `codex/tensorrt`。使用 RDK S100P 时，在完整克隆中执行 `git switch codex/bpu`。

## 实测数据

| 320 × 512 引擎 | 大小 | 单路吞吐 | 0.3–2 m | 2–6 m | 6–20 m |
|---|---:|---:|---:|---:|---:|
| **FP16 混合精度** | 50.41 MiB | **62.73 FPS** | **0.317%** | **1.151%** | **2.284%** |
| FC1 INT8 · 第 10、11 块 | 49.57 MiB | 62.52 FPS | 0.349% | 1.426% | 2.757% |
| FC1 INT8 · 全部 12 块 | 44.82 MiB | 59.37 FPS | 2.797% | 10.660% | 21.930% |

实测平台为 Orin Nano 8GB、JetPack 6.2.1、TensorRT 10.3、CUDA 12.6，使用 MAXN_SUPER。单路吞吐取三轮交替测试的中位数，每轮预热 30 帧、计时 300 帧，重复使用一张解码校正好的图。测试期间有其他视觉任务运行。

在选层后新增的 48 帧上，缩小 INT8 范围使 2–6 m 段误差由 10.66% 降至 1.43%，相对 FP16 没有稳定加速。百分比衡量同分辨率下相对 PyTorch FP32 的转换偏差，实测距离精度需要独立真值。

## 快速开始

按[公共说明](common/README.md)准备开发机环境、上游源码和本地 DP2-S 权重，设置 `DP2_SRC` 和 `DP2_CKPT`。使用已校正的 16∶10 图像。

```bash
python common/prepare.py --upstream "$DP2_SRC" --images /path/to/calibration \
  --size 320x512 --out out/cal320
python tensorrt/export_fc1.py --upstream "$DP2_SRC" --checkpoint "$DP2_CKPT" \
  --calib out/cal320 --out out/trt320 --keep 10 11
```

一次生成浮点图、12 层 FC1 量化图和保留第 10、11 块的选层图。仅需浮点图时将 `--keep 10 11` 换为 `--float-only`。已有 12 层图可以直接运行[选层脚本](tensorrt/select_fc1.py)，无需再次校准。

将需要的 ONNX 放到板端 `models/`，准备 TensorRT、ONNX Parser、CUDA、nvcc、OpenCV 4 和 yaml-cpp 开发环境。

```bash
cmake -S tensorrt -B build-trt -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build-trt -j1
RUN=build-trt/dp2_run
MODEL=models/dp2s_float.engine
build-trt/dp2_build models/dp2s_float.onnx "$MODEL"
FX=256  # 请替换为输入文件宽度下的校正焦距，单位像素
"$RUN" "$MODEL" image.png --fx="$FX" --out=out/pred
```

输出毫米深度图 `000000_mm.png` 和伪彩图 `000000_color.png`。通过 `--layers=layers.json` 检查实际层精度。焦距换算、留出集评测和计时范围见[板端运行说明](common/README.md)。

## 无相机回放

按[完整部署说明](tensorrt/README.md)准备 320 × 512 的 FP16、两层 INT8 和 288 × 512 的前视 FP16 引擎，以及 GStreamer 编解码插件。

```bash
bash tensorrt/smoke.sh build-trt models
```

[三路程序](tensorrt/src/three.cpp)使用独立硬件解码器、执行上下文和 CUDA 流。[CUDA 前处理](tensorrt/src/rectify.cu)融合去畸变和面积缩小。5 秒合成短测每路输出 100 帧，两轮 120 秒 FP16 原尺寸录像回放每路平均 18.56–19.51 FPS。验证范围为文件回放，不涵盖摄像头采集与同步。

本项目基于 [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2)。上游模型及衍生物仅限非商业研究。[许可说明](NOTICE.md) · [贡献指南](CONTRIBUTING.md)
