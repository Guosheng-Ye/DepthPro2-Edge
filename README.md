![Depth Pro 2-S on RDK S100P · BPU INT16 · C++17](docs/banner.svg)

<p align="center">
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml?query=branch%3Adev%2Fbpu"><img src="https://github.com/Guosheng-Ye/DepthPro2-Edge/actions/workflows/ci.yml/badge.svg?branch=dev%2Fbpu" alt="dev/bpu host tests"></a>
  <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/releases/latest"><img src="https://img.shields.io/github/v/release/Guosheng-Ye/DepthPro2-Edge?color=087b69" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Guosheng-Ye/DepthPro2-Edge?color=385783" alt="Source license"></a>
  <a href="https://guosheng-ye.github.io/DepthPro2-Edge/?en"><img src="https://img.shields.io/badge/Pages-Depth%20demo-5368bf" alt="Interactive depth demo"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a> &nbsp; | &nbsp;
  <a href="#quick-start">Quick start</a> · <a href="#results">Results</a> ·
  <a href="#cameras-and-video">Cameras and video</a> · <a href="docs/benchmark.md">RGB-D</a> · <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/issues/new/choose">Report an issue</a>
</p>

# Depth Pro 2-S on RDK S100P

Estimate metric depth from cameras, RTSP streams, images or video in C++17 with **INT16 inference on the S100P BPU**. Compile an HBM with OpenExplorer and run it with DNN/UCP.

**Branch** `dev/bpu` · [Switch to `dev/tensorrt`](https://github.com/Guosheng-Ye/DepthPro2-Edge/tree/dev/tensorrt) · [Interactive demo](https://guosheng-ye.github.io/DepthPro2-Edge/?en) · [v0.1.2 notes](docs/releases/v0.1.2.md)

## Public RGB-D comparison

![RGB, registered Kinect depth, PyTorch FP32 and three board outputs](docs/figures/desk.png)

[**48 frames · results and reproduction**](docs/benchmark.md) · [LayerNorm diagnostics](docs/quantization.md)

[TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) fr1/desk, Sturm et al. · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Cropped, resized and colorized with a shared scale. Gray marks missing Kinect depth.

On the public sequence the S100P measured **0.1668 AbsRel** against the sensor, compared with **0.1397** for PyTorch FP32. Median deviation from FP32 was **2.345%**.

## Results

The following timing and distance bands come from separate tests with private inputs.

| Input H × W | Device inference | 0.3–2 m | 2–6 m | 6–20 m |
|---|---:|---:|---:|---:|
| **320 × 512** | **11.9 ms** | **1.4%** | **1.4%** | **4.6%** |
| 384 × 608 | 19.5 ms | 3.1% | 2.4% | 5.8% |

Single-thread device timing on RDK S100P, batch 1. The percentages measure median absolute relative deviation from same-size PyTorch FP32 on 45 held-out frames. The 320 × 512 model used 71 calibration frames. For sensor measurements see the [public sequence](docs/benchmark.md). See [how the bands are computed](docs/guide.md#reading-the-reports).

## Quick start

Run from the repository or extracted package root. Already have a model for your board? Start at step 2. Supply your own weights and SDK.

### 1. Export on the host

Follow the [host setup](docs/guide.md#development-machine) for the upstream code, checkpoint and Python environment. Put rectified 16:10 images in `data/calibration/`. If you use the [public calibration example](docs/guide.md#public-calibration) to generate `out/cal320/`, skip the first command.

```bash
python common/prepare.py --images data/calibration --out out/cal320
```

**Export the model**

```bash
python bpu/export.py --calib out/cal320 --out out/bpu320
bash bpu/compile.sh out/bpu320
```

The [compiler wrapper](bpu/compile.sh) uses the OpenExplorer 3.7.0 Docker image with a 20 GiB memory limit. The [configuration](bpu/config.yaml.in) targets `nash-m`.

### 2. Build on S100P

Install Hobot DNN/UCP, OpenCV 4 and yaml-cpp development packages. Copy the HBM from `out/bpu320/bpu_model_output/` to `models/` on the board.

```bash
cmake -S bpu -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
```

### 3. Run the first frame

The runner loads `models/depthpro2-s_320x512_int16_nashm.hbm` by default. Try a generated frame to check model loading, inference and PNG output.

```bash
./build/dp2_run --demo
```

Open `out/demo/000000_color.png` for the preview and `out/demo/000000_mm.png` for 16-bit depth in millimeters.

**Use your own image**

Put `image.png` in the project root and replace `420` with the horizontal focal length in pixels at the rectified image width.

```bash
./build/dp2_run image.png --fx=420 --crop --out=out/pred
```

For a custom HBM, place the model before the image, e.g. `./build/dp2_run models/custom.hbm image.png --fx=420 --crop --out=out/pred`.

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

S100P tests covered HBM inference and PNG output. The new media options and shorter commands have host coverage and still need an S100P run. [Deployment notes](bpu/README.md)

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
