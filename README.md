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

**Branch** `dev/bpu` · [Switch to `dev/tensorrt`](https://github.com/Guosheng-Ye/DepthPro2-Edge/tree/dev/tensorrt) · [Interactive demo](https://guosheng-ye.github.io/DepthPro2-Edge/?en) · [v0.1.1 notes](docs/releases/v0.1.1.md)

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

**No calibration images?** Use the [public calibration example](docs/guide.md#public-calibration) to create `out/cal320`, then go straight to the export command below.

### 1. Export on the host

Follow the [setup guide](docs/guide.md#development-machine) for the upstream checkout and local DP2-S checkpoint. Use a directory of rectified 16:10 images. Keep evaluation scenes separate.

```bash
python common/prepare.py --upstream "$DP2_SRC" --images /path/to/calibration \
  --size 320x512 --out out/cal320
python bpu/export.py --upstream "$DP2_SRC" --checkpoint "$DP2_CKPT" \
  --calib out/cal320 --out out/bpu320
bash bpu/compile.sh out/bpu320
```

The [compiler wrapper](bpu/compile.sh) runs an installed OpenExplorer 3.7.0 Docker image with a 20 GiB memory limit. Set `OE_IMAGE` to override the image. The [configuration](bpu/config.yaml.in) targets `nash-m` with externally normalized float32 input and float32 output. Copy the HBM from `out/bpu320/bpu_model_output/` to `models/` in the board checkout.

### 2. Build and test on the board

Install OpenCV 4 and yaml-cpp development packages alongside the Hobot DNN and UCP SDK.

```bash
cmake -S bpu -B build-bpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-bpu -j1
RUN=build-bpu/dp2_run
MODEL=models/depthpro2-s_320x512_int16_nashm.hbm
bash bpu/smoke.sh "$RUN" "$MODEL"
```

The [smoke test](bpu/smoke.sh) generates a temporary BMP, runs the HBM and checks both depth images. Only the test-pattern generator uses Python. For your own rectified image, substitute its calibrated horizontal focal length in pixels.

```bash
FX=256  # example for a 512-pixel-wide image
"$RUN" "$MODEL" image.png --fx="$FX" --out=out/pred
```

The first outputs are `000000_mm.png` (16-bit millimeters) and `000000_color.png` (preview). See [raw camera input, evaluation and benchmarking](docs/guide.md#target-device).

## Cameras and video

Use the runner built from this branch. Replace the calibration files and `RTSP_URL` with your camera settings.

```bash
# Capture one frame as a 16-bit millimeter PNG and a color preview
"$RUN" "$MODEL" 0 --camera=cam.yaml --crop --frames=1 --out=out/snapshot

# Record color depth video from a network camera or a local clip
"$RUN" "$MODEL" "$RTSP_URL" --camera=network.yaml --crop --frames=300 --video-out=out/live.mp4
"$RUN" "$MODEL" input.mp4 --camera=cam.yaml --crop --video-out=out/depth.avi
```

Use `0` or `/dev/video0` for the first V4L2 device. For rectified footage use `--fx` in place of `--camera`. The optional `--crop` center-crops and adjusts intrinsics when aspect ratios differ. [Calibration, image sequences and live streaming with `--stream-out`](docs/guide.md#cameras-and-streams).

S100P tests covered HBM inference and PNG output. The new capture, recording and streaming paths have host tests and still need an S100P run. [Deployment and test notes](bpu/README.md)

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
