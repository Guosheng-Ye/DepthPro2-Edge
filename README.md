![Depth Pro 2-S on RDK S100P · BPU INT16 · C++17](docs/banner.svg)

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a> &nbsp; | &nbsp;
  <a href="#quick-start">Quick start</a> · <a href="#results">Results</a> ·
  <a href="docs/guide.md">Evaluation</a> · <a href="NOTICE.md">Licensing</a>
</p>

# Depth Pro 2-S on RDK S100P

Convert a single RGB image to metric depth with **INT16 inference on the S100P BPU**. Export the model with PyTorch, compile an HBM with OpenExplorer and run it in C++17. A generated test pattern lets you check the complete board path without a camera.

**Branch** `codex/bpu` · For Jetson Orin Nano, use `git switch codex/tensorrt` in a full clone.

## Results

| Input H × W | Device inference | 0.3–2 m | 2–6 m | 6–20 m |
|---|---:|---:|---:|---:|
| **320 × 512** | **11.9 ms** | **1.4%** | **1.4%** | **4.6%** |
| 384 × 608 | 19.5 ms | 3.1% | 2.4% | 5.8% |

Single-thread device timing on RDK S100P, batch 1. The percentages measure median absolute relative deviation from same-size PyTorch FP32 on 45 held-out frames. The 320 × 512 model used 71 calibration frames. Physical distance accuracy requires independent ground truth. See [how the bands are computed](docs/guide.md#reading-the-reports).

## Quick start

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

## Why scale LayerNorm?

In an early INT16 experiment, a cosine similarity of 0.996 hid a large depth scale error. High-amplitude prefix tokens dominated the range used for squared activations. The [exporter](bpu/export.py) rewrites the 24 encoder LayerNorms so that each token is bounded before squaring.

```text
m = max(max(abs(x)), 1e-6)       per token
y = x / m
LN(x, epsilon) = LN(y, epsilon / m²)
```

The affine parameters stay unchanged. The script reports the first-frame floating-point difference before compilation. Use the [host tests](docs/guide.md#local-tests) to check both tiny and high-amplitude tokens without loading weights.

## Research use

This independent implementation builds on [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2). Bring your own checkpoint and SDK. The upstream model and derivatives are limited to non-commercial research. [Attribution and license status](NOTICE.md) · [Contributing](CONTRIBUTING.md)
