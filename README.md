![Depth Pro 2-S on Jetson Orin Nano · TensorRT · FP16 and INT8](docs/banner.svg)

<p align="center">
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml?query=branch%3Adev%2Ftensorrt"><img src="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml/badge.svg?branch=dev%2Ftensorrt" alt="dev/tensorrt host tests"></a>
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/releases/latest"><img src="https://img.shields.io/github/v/release/Guosheng-Ye/DepthPro2-Edge?color=087b69" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Guosheng-Ye/DepthPro2-Edge?color=385783" alt="Source license"></a>
  <a href="https://guosheng-ye.github.io/DepthPro2-Edge/?en"><img src="https://img.shields.io/badge/Pages-Depth%20demo-5368bf" alt="Interactive depth demo"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a> &nbsp; | &nbsp;
  <a href="#quick-start">Quick start</a> · <a href="#results">Results</a> ·
  <a href="#cameras-and-video">Cameras and video</a> · <a href="docs/benchmark.md">RGB-D</a> · <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/issues/new/choose">Report an issue</a>
</p>

# Depth Pro 2-S on Jetson Orin Nano

Estimate metric depth from cameras, RTSP streams, images or video in C++17 with **TensorRT FP16**. Select individual FC1 layers for INT8 and measure the effect on depth.

**Branch** `dev/tensorrt` · [Switch to `dev/bpu`](https://github.com/Guosheng-Ye/DepthPro2-Edge/tree/dev/bpu) · [Interactive demo](https://guosheng-ye.github.io/DepthPro2-Edge/?en) · [v0.1.2 notes](docs/releases/v0.1.2.md)

## Public RGB-D comparison

![RGB, registered Kinect depth, PyTorch FP32 and three board outputs](docs/figures/desk.png)

[**48 frames · results and reproduction**](docs/benchmark.md) · [INT8 sensitivity](docs/quantization.md)

[TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) fr1/desk, Sturm et al. · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped, resized and colorized with a shared scale. Gray marks missing Kinect depth.

On the public sequence the Jetson measured **0.1401 AbsRel** for FP16 and **0.1404** for two-layer INT8 against the sensor. Their median deviations from FP32 were **0.098%** and **0.206%**.

## Results

The following timing and distance bands come from separate tests with private inputs.

| 320 × 512 engine | Size | Single stream | 0.3–2 m | 2–6 m | 6–20 m |
|---|---:|---:|---:|---:|---:|
| **FP16 mixed** | 50.41 MiB | **62.73 FPS** | **0.317%** | **1.151%** | **2.284%** |
| INT8 FC1 · blocks 10, 11 | 49.57 MiB | 62.52 FPS | 0.349% | 1.426% | 2.757% |
| INT8 FC1 · all 12 blocks | 44.82 MiB | 59.37 FPS | 2.797% | 10.660% | 21.930% |

Jetson Orin Nano 8 GB, JetPack 6.2.1, TensorRT 10.3, CUDA 12.6, MAXN_SUPER. Single-stream throughput is the median of three alternating 300-frame trials after 30 warmups using one decoded, rectified image. Other vision workloads were active.

The error columns compare 48 held-out frames against PyTorch FP32 at the same resolution. Quantizing only two FC1 layers reduced the 2–6 m deviation from 10.66% to 1.43%. There was no consistent speedup over FP16. These [conversion errors](docs/guide.md#reading-the-reports) quantify agreement with FP32. For sensor measurements see the [public sequence](docs/benchmark.md).

## Quick start

Run from the repository or extracted package root. Already have a model for your board? Start at step 2. Supply your own weights and SDK.

### 1. Export on the host

Follow the [host setup](docs/guide.md#development-machine) for the upstream code, checkpoint and Python environment. Put rectified 16:10 images in `data/calibration/`. If you use the [public calibration example](docs/guide.md#public-calibration) to generate `out/cal320/`, skip the first command.

```bash
python common/prepare.py --images data/calibration --out out/cal320
```

**Export the model**

```bash
python tensorrt/export_fc1.py --calib out/cal320 --out out/trt320 --keep 10 11
```

The exporter writes floating-point, all-FC1 INT8 and selective INT8 graphs to `out/trt320/`. For FP16 only, replace `--keep 10 11` with `--float-only`. [Layer selection](tensorrt/select_fc1.py)

### 2. Build on Jetson

Install TensorRT with ONNX Parser, CUDA with nvcc, OpenCV 4 and yaml-cpp development packages. Copy `out/trt320/dp2s_float.onnx` to `models/` on the board. Skip engine generation if you already have an engine built for this device.

```bash
cmake -S tensorrt -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build -j1
```

**Build the FP16 engine**

```bash
./build/dp2_build models/dp2s_float.onnx models/dp2s_float.engine
```

### 3. Run the first frame

The runner loads `models/dp2s_float.engine` by default. Try a generated frame to check model loading, inference and PNG output.

```bash
./build/dp2_run --demo
```

Open `out/demo/000000_color.png` for the preview and `out/demo/000000_mm.png` for 16-bit depth in millimeters.

**Use your own image**

Put `image.png` in the project root and replace `420` with the horizontal focal length in pixels at the rectified image width.

```bash
./build/dp2_run image.png --fx=420 --crop --out=out/pred
```

**Try selective INT8**

Copy `dp2s_selective.onnx` to `models/` and specify the resulting engine explicitly.

```bash
./build/dp2_build models/dp2s_selective.onnx models/dp2s_selective.engine
./build/dp2_run models/dp2s_selective.engine image.png --fx=420 --crop --out=out/int8
```

## Cameras and video

Pick one example. Replace `cam.yaml` with the calibration for the source. The optional `--crop` center-crops and adjusts intrinsics if aspect ratios differ.

**Capture one frame from a USB camera**

```bash
./build/dp2_run 0 --camera=cam.yaml --crop --frames=1 --out=out/snapshot
```

**Convert a local video to color depth**

```bash
./build/dp2_run input.mp4 --camera=cam.yaml --crop --video-out=out/depth.mp4
```

**Record 300 RTSP frames using your camera URL**

```bash
./build/dp2_run 'rtsp://camera.example:554/live' --camera=cam.yaml --crop --frames=300 --video-out=out/live.mp4
```

[Calibration, image sequences and streaming](docs/guide.md#cameras-and-streams) · [Evaluation and timing](docs/guide.md#target-device)

Orin Nano tests covered synthetic live input, RTSP, RTP/JPEG output and file I/O. USB and CSI capture remain untested. [Deployment notes](tensorrt/README.md)

## Quantization notes

The [exporter](tensorrt/export_fc1.py) scales the residual stream and folds per-channel factors into LayerNorm and FC1 before quantization. Activations use per-tensor scales and weights use per-output-channel scales. The [builder](tensorrt/src/build.cpp) requests FP32 for the first block's attention scores and softmax to address overflow. Fused attention may obscure internal precision in the engine inspector.

![INT8 sensitivity](docs/figures/sensitivity.png)

With public calibration data, the eight-frame ONNX Runtime CPU study measured **0.844%** median deviation for all 12 FC1s and **0.089%** for blocks 10 and 11 together. Both calibration sets ranked these two blocks lowest for individual error. [How the study differs from the Jetson measurements](docs/quantization.md).

[Run local tests](docs/guide.md#local-tests) · [Contributing](CONTRIBUTING.md) · [Third-party terms](NOTICE.md)

Independent research implementation based on [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2). The upstream model and its derivatives are limited to non-commercial research. Weights and SDKs are excluded.

Original code is licensed under [Apache-2.0](LICENSE). [Model and dataset terms](NOTICE.md) apply separately.
