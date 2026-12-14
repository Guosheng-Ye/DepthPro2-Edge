![Depth Pro 2-S on Jetson Orin Nano · TensorRT · FP16 and INT8](docs/banner.svg)

<p align="center">
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml?query=branch%3Adev%2Ftensorrt"><img src="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml/badge.svg?branch=dev%2Ftensorrt" alt="dev/tensorrt host tests"></a>
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/releases/latest"><img src="https://img.shields.io/github/v/release/Guosheng-Ye/DepthPro2-Edge?color=087b69" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Guosheng-Ye/DepthPro2-Edge?color=385783" alt="Source license"></a>
  <a href="https://guosheng-ye.github.io/DepthPro2-Edge/?en"><img src="https://img.shields.io/badge/Pages-Depth%20demo-5368bf" alt="Interactive depth demo"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a> &nbsp; | &nbsp;
  <a href="#quick-start">Quick start</a> · <a href="#public-results">Results</a> ·
  <a href="#cameras-and-video">Cameras and video</a> · <a href="docs/benchmark.md">RGB-D</a> · <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/issues/new/choose">Report an issue</a>
</p>

# Depth Pro 2-S on Jetson Orin Nano

Estimate metric depth from cameras, RTSP streams, images or video in C++17 with **TensorRT FP16**. Select individual FC1 layers for INT8 and measure the effect on depth.

[**Download depthpro2-tensorrt.zip**](https://github.com/Guosheng-Ye/DepthPro2-Edge/releases/download/v0.2.0/depthpro2-tensorrt.zip) · **Branch** `dev/tensorrt` · [Switch to `dev/bpu`](https://github.com/Guosheng-Ye/DepthPro2-Edge/tree/dev/bpu) · [Interactive demo](https://guosheng-ye.github.io/DepthPro2-Edge/?en) · [v0.2.0 notes](docs/releases/v0.2.0.md)

## Public results

![RGB, Kinect, FP32, HBM simulation and Jetson predictions](docs/figures/desk.png)

TUM RGB-D · 48 fr3/cabinet calibration frames · 48 fr1/desk evaluation frames · 320 × 512

| Model and execution | AbsRel ↓ | RMSE (m) ↓ | Median vs FP32 ↓ |
|---|---:|---:|---:|
| PyTorch FP32 | 0.13973 | 0.21393 | — |
| **Orin Nano · FP16** | **0.14015** | **0.21424** | **0.098%** |
| Orin Nano · INT8 FC1 10 + 11 | 0.14019 | 0.21515 | 0.185% |
| Orin Nano · INT8 FC1 0–11 | 0.14180 | 0.21824 | 0.874% |

Measured on Orin Nano 8 GB with JetPack 6.2.1 and TensorRT 10.3. Start with FP16 and compare INT8 on your data. [**Reproduce and score**](docs/benchmark.md) · [Quantization study](docs/quantization.md)

[TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), Sturm et al. · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped, resized and colorized. Gray indicates missing sensor data.

## Quick start

Extract `depthpro2-tensorrt.zip` on the host and in the board user's home directory. Run commands from `depthpro2-tensorrt/` on each machine. If you have a compatible `models/dp2s_float.engine` on this Jetson, start at step 3 and skip `dp2_build`.

### 1. Prepare calibration data on the host

Use Linux x86-64 with Python 3.12, venv, Git and curl. Read the [Apple model terms](NOTICE.md) first. Setup clones the upstream code and installs CPU PyTorch. The curl command downloads the 97 MB S checkpoint from Apple. For [your own images](docs/guide.md#calibration-and-held-out-data), replace the last line.

```bash
bash common/setup_cpu.sh
source common/activate.sh
curl -fL --retry 3 --retry-all-errors https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-s-bgcc6f8bg3.pt -o models/depthpro2-s-bgcc6f8bg3.pt
bash research/prepare_tum.sh calibration
```

Continue after `Wrote 48 frames`. In a new shell run `source common/activate.sh` first.

### 2. Export and transfer from the host

Export the float, selective INT8 and full FC1 INT8 graphs together. For FP16 only, use `--float-only` in place of `--keep 10 11` and copy only `dp2s_float.onnx`.

```bash
python tensorrt/export_fc1.py --calib out/cal320 --out out/trt320 --keep 10 11
```

Replace `jetson` in both commands with your SSH alias or `user@host`.

```bash
ssh jetson 'mkdir -p ~/depthpro2-tensorrt/models'
scp out/trt320/dp2s_float.onnx jetson:depthpro2-tensorrt/models/
```

If you exported the INT8 graphs, transfer these two files as well.

```bash
scp out/trt320/dp2s_selective.onnx out/trt320/dp2s_fc1_qdq.onnx jetson:depthpro2-tensorrt/models/
```

### 3. Build and run on Jetson

On the board install CMake 3.18+, a C++17 compiler, OpenCV 4 and yaml-cpp development files, plus TensorRT, ONNX Parser, CUDA, nvcc. Allow 3–4 minutes per engine. Wait for `Saved`.

```bash
cmake -S tensorrt -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build -j1
./build/dp2_build models/dp2s_float.onnx models/dp2s_float.engine
./build/dp2_run --demo
```

The runner loads `models/dp2s_float.engine`, generates a frame and saves `out/demo/000000_mm.png` (16-bit millimeters) and `out/demo/000000_color.png` (preview).

**Optional INT8 builds** for FC1 in blocks 10 and 11 and in all 12 blocks.

```bash
./build/dp2_build models/dp2s_selective.onnx models/dp2s_selective.engine
./build/dp2_build models/dp2s_fc1_qdq.onnx models/dp2s_fc1_qdq.engine
```

### 4. Use an image or evaluate the public sequence

Place a rectified image in the root. Replace `420` with its horizontal focal length in pixels. For a custom model put its path before the image.

```bash
./build/dp2_run image.png --fx=420 --crop --out=out/pred
```

If you built the selective INT8 engine, compare it on the same image.

```bash
./build/dp2_run models/dp2s_selective.engine image.png --fx=420 --crop --out=out/int8
```

**No images yet?** Follow the [single-platform benchmark](docs/benchmark.md) to prepare the separate fr1/desk sequence, predict depth, score and plot.

After copying the RGB folder to the board as described in the benchmark, try public frame 14.

```bash
./build/dp2_run out/tum/data/rgb/000014.png --fx=420 --out=out/desk14
```

## Cameras and video

Pick one example. Replace `cam.yaml` with the calibration for the source. The optional `--crop` center-crops and adjusts intrinsics if aspect ratios differ.

**Record a synthetic live stream** with GStreamer-enabled OpenCV.

```bash
./build/dp2_run 'gst:videotestsrc is-live=true ! video/x-raw,format=BGR,width=512,height=320,framerate=12/1 ! appsink max-buffers=1 drop=true sync=false' --fx=320 --frames=12 --video-out=out/test.mp4
```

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

## Historical device results

The following timing and distance bands come from separate tests with private inputs.

| 320 × 512 engine | Size | Single stream | 0.3–2 m | 2–6 m | 6–20 m |
|---|---:|---:|---:|---:|---:|
| **FP16 mixed** | 50.41 MiB | **62.73 FPS** | **0.317%** | **1.151%** | **2.284%** |
| INT8 FC1 · blocks 10, 11 | 49.57 MiB | 62.52 FPS | 0.349% | 1.426% | 2.757% |
| INT8 FC1 · all 12 blocks | 44.82 MiB | 59.37 FPS | 2.797% | 10.660% | 21.930% |

Jetson Orin Nano 8 GB, JetPack 6.2.1, TensorRT 10.3, CUDA 12.6, MAXN_SUPER. Single-stream throughput is the median of three alternating 300-frame trials after 30 warmups using one decoded, rectified image. Other vision workloads were active.

The error columns compare 48 held-out frames against PyTorch FP32 at the same resolution. Quantizing only two FC1 layers reduced the 2–6 m deviation from 10.66% to 1.43%. There was no consistent speedup over FP16. These [conversion errors](docs/guide.md#reading-the-reports) quantify agreement with FP32. For sensor measurements see the [public sequence](docs/benchmark.md).

## Quantization notes

The [exporter](tensorrt/export_fc1.py) scales the residual stream and folds per-channel factors into LayerNorm and FC1 before quantization. Activations use per-tensor scales and weights use per-output-channel scales. The [builder](tensorrt/src/build.cpp) requests FP32 for the first block's attention scores and softmax to address overflow. Fused attention may obscure internal precision in the engine inspector.

![INT8 sensitivity](docs/figures/sensitivity.png)

With public calibration data, the eight-frame ONNX Runtime CPU study measured **0.844%** median deviation for all 12 FC1s and **0.089%** for blocks 10 and 11 together. Both calibration sets ranked these two blocks lowest for individual error. [How the study differs from the Jetson measurements](docs/quantization.md).

[Run local tests](docs/guide.md#local-tests) · [Contributing](CONTRIBUTING.md) · [Third-party terms](NOTICE.md)

Independent research implementation based on [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2). The upstream model and its derivatives are limited to non-commercial research. Weights and SDKs are excluded.

Original code is licensed under [Apache-2.0](LICENSE). [Model and dataset terms](NOTICE.md) apply separately.
