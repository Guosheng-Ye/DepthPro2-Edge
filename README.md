![Depth Pro 2-S on RDK S100P · BPU INT16 · C++17](docs/banner.svg)

<p align="center">
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml?query=branch%3Adev%2Fbpu"><img src="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml/badge.svg?branch=dev%2Fbpu" alt="dev/bpu host tests"></a>
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/releases/latest"><img src="https://img.shields.io/github/v/release/Guosheng-Ye/DepthPro2-Edge?color=087b69" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Guosheng-Ye/DepthPro2-Edge?color=385783" alt="Source license"></a>
  <a href="https://guosheng-ye.github.io/DepthPro2-Edge/?en"><img src="https://img.shields.io/badge/Pages-Depth%20demo-5368bf" alt="Interactive depth demo"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a> &nbsp; | &nbsp;
  <a href="#quick-start">Quick start</a> · <a href="#public-results">Results</a> ·
  <a href="#cameras-and-video">Cameras and video</a> · <a href="docs/benchmark.md">RGB-D</a> · <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/issues/new/choose">Report an issue</a>
</p>

# Depth Pro 2-S on RDK S100P

Estimate metric depth from cameras, RTSP streams, images or video in C++17 with **INT16 inference on the S100P BPU**. Compile an HBM with OpenExplorer and run it with DNN/UCP.

[**Download depthpro2-bpu.zip**](https://github.com/Guosheng-Ye/DepthPro2-Edge/releases/download/v0.2.0/depthpro2-bpu.zip) · **Branch** `dev/bpu` · [Switch to `dev/tensorrt`](https://github.com/Guosheng-Ye/DepthPro2-Edge/tree/dev/tensorrt) · [Interactive demo](https://guosheng-ye.github.io/DepthPro2-Edge/?en) · [v0.2.0 notes](docs/releases/v0.2.0.md)

## Public results

![RGB, Kinect, FP32, HBM simulation and Jetson predictions](docs/figures/desk.png)

TUM RGB-D · 48 fr3/cabinet calibration frames · 48 fr1/desk evaluation frames · 320 × 512

| Model and execution | AbsRel ↓ | RMSE (m) ↓ | Median vs FP32 ↓ |
|---|---:|---:|---:|
| PyTorch FP32 | 0.13973 | 0.21393 | — |
| **INT16 HBM · OE x86 simulation** | **0.15375** | **0.24104** | **2.056%** |

This run used the compiled HBM in the simulator. Historical S100P device timings are listed separately below. [**Reproduce and score**](docs/benchmark.md) · [Quantization study](docs/quantization.md)

[TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), Sturm et al. · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped, resized and colorized. Gray indicates missing sensor data.

## Quick start

Extract `depthpro2-bpu.zip` on the host and in the board user's home directory. Run commands from `depthpro2-bpu/` on each machine. If you already have a compiled model, place it under `models/` on the board and start at step 3.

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

Install Docker and obtain the [OpenExplorer 3.7.0 S100/S600 CPU image](bpu/README.md). The 320×512 build took about 73 minutes with a 20 GiB container limit.

```bash
python bpu/export.py --calib out/cal320 --out out/bpu320
bash bpu/compile.sh out/bpu320
```

Wait for `The hb_compile completes running.` before copying the HBM. Without a board, continue with [offline HBM simulation](docs/benchmark.md).

Replace `s100p` in both commands with your SSH alias or `user@host`.

```bash
ssh s100p 'mkdir -p ~/depthpro2-bpu/models'
scp out/bpu320/bpu_model_output/depthpro2-s_320x512_int16_nashm.hbm s100p:depthpro2-bpu/models/
```

### 3. Build and run on S100P

On the board install CMake 3.18+, a C++17 compiler, OpenCV 4 and yaml-cpp development files, plus Hobot DNN/UCP.

```bash
cmake -S bpu -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
./build/dp2_run --demo
```

The runner loads `models/depthpro2-s_320x512_int16_nashm.hbm`, generates a frame and saves `out/demo/000000_mm.png` (16-bit millimeters) and `out/demo/000000_color.png` (preview).

### 4. Use an image or evaluate the public sequence

Place a rectified image in the root. Replace `420` with its horizontal focal length in pixels. For a custom model put its path before the image.

```bash
./build/dp2_run image.png --fx=420 --crop --out=out/pred
```

For a different HBM, substitute its filename below.

```bash
./build/dp2_run models/custom.hbm image.png --fx=420 --crop --out=out/custom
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

S100P tests covered HBM inference and PNG output. The new media options and shorter commands have host coverage and still need an S100P run. [Deployment notes](bpu/README.md)

## Historical device results

The following timing and distance bands come from separate tests with private inputs.

| Input H × W | Device inference | 0.3–2 m | 2–6 m | 6–20 m |
|---|---:|---:|---:|---:|
| **320 × 512** | **11.9 ms** | **1.4%** | **1.4%** | **4.6%** |
| 384 × 608 | 19.5 ms | 3.1% | 2.4% | 5.8% |

Single-thread device timing on RDK S100P, batch 1. The percentages measure median absolute relative deviation from same-size PyTorch FP32 on 45 held-out frames. The 320 × 512 model used 71 calibration frames. For sensor measurements see the [public sequence](docs/benchmark.md). See [how the bands are computed](docs/guide.md#reading-the-reports).

## Why scale LayerNorm?

In an early INT16 experiment, a cosine similarity of 0.996 hid a large depth scale error. High-amplitude prefix tokens dominated the range used for squared activations. The [exporter](bpu/export.py) rewrites the 24 encoder LayerNorms so that each token is bounded before squaring.

```text
m = max(max(abs(x)), 1e-6)       per token
y = x / m
LN(x, epsilon) = LN(y, epsilon / m²)
```

The affine parameters stay unchanged. The script reports the first-frame floating-point difference before compilation. Use the [host tests](docs/guide.md#local-tests) to check both tiny and high-amplitude tokens without loading weights.

![LayerNorm diagnostics](docs/figures/layernorm.png)

In a symmetric INT16 simulation, **95.5%** of the centered squared patch values rounded to zero in block 7, Norm 1. Token scaling reduced this to **5.9%**. [See the assumptions and reproduce the experiment](docs/quantization.md).

## Research use

This independent implementation builds on [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2). Bring your own checkpoint and SDK. The upstream model and derivatives are limited to non-commercial research. [Third-party terms](NOTICE.md) · [Contributing](CONTRIBUTING.md)

Original code is licensed under [Apache-2.0](LICENSE). [Model and dataset terms](NOTICE.md) apply separately.
