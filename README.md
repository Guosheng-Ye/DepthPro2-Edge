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
  <a href="#three-stream-replay">Three streams</a> · <a href="docs/benchmark.md">RGB-D</a> · <a href="https://github.com/Guosheng-Ye/DepthPro2-Edge/issues/new/choose">Report an issue</a>
</p>

# Depth Pro 2-S on Jetson Orin Nano

Build a TensorRT engine for monocular metric depth, run images and video from C++17, and measure how INT8 changes the result. **Start with FP16 mixed precision.** The optional INT8 path lets you select which encoder blocks to quantize.

**Branch** `dev/tensorrt` · [Switch to `dev/bpu`](https://github.com/Guosheng-Ye/DepthPro2-Edge/tree/dev/bpu) · [Interactive demo](https://guosheng-ye.github.io/DepthPro2-Edge/?en) · [v0.1.0 notes](docs/releases/v0.1.0.md)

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

**No calibration images?** Use the [public calibration example](docs/guide.md#public-calibration) to create `out/cal320`, then go straight to the export command below.

### 1. Export on the host

Prepare the [upstream checkout and local DP2-S checkpoint](docs/guide.md#development-machine). Use a directory of rectified 16:10 images.

```bash
python common/prepare.py --upstream "$DP2_SRC" --images /path/to/calibration \
  --size 320x512 --out out/cal320
python tensorrt/export_fc1.py --upstream "$DP2_SRC" --checkpoint "$DP2_CKPT" \
  --calib out/cal320 --out out/trt320 --keep 10 11
```

| Export | Purpose |
|---|---|
| `dp2s_float.onnx` | Residual-scaled graph for the FP16 builder |
| `dp2s_fc1_qdq.onnx` | Activation and weight Q/DQ for all 12 encoder FC1 layers |
| `dp2s_selective.onnx` | Additional Q/DQ graph with only the requested zero-based blocks |

For just the floating-point graph, replace `--keep 10 11` with `--float-only`. To experiment with other layer sets without recalibrating, use the [standalone selector](tensorrt/select_fc1.py).

```bash
python tensorrt/select_fc1.py out/trt320/dp2s_fc1_qdq.onnx \
  out/trt320/last-block.onnx --keep 11
```

### 2. Build and run on the Jetson

Copy the desired ONNX files to `models/` on the Jetson. Install TensorRT with ONNX Parser, CUDA with nvcc, OpenCV 4 and yaml-cpp development packages. Compile each engine on its target device.

```bash
cmake -S tensorrt -B build-trt -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build-trt -j1
RUN=build-trt/dp2_run
MODEL=models/dp2s_float.engine
build-trt/dp2_build models/dp2s_float.onnx "$MODEL"
FX=256  # substitute the calibrated focal length at the width of your rectified input
"$RUN" "$MODEL" image.png --fx="$FX" --out=out/pred
```

The first outputs are `000000_mm.png` and `000000_color.png`. Repeat `dp2_build` with the selective ONNX to compare INT8. Add `--layers=layers.json` to the inference command to inspect the TensorRT implementation. See [evaluation and benchmarking](docs/guide.md#target-device).

## Three-stream replay

The [replay program](tensorrt/src/three.cpp) uses independent hardware decoders, execution contexts and CUDA streams. The [CUDA kernel](tensorrt/src/rectify.cu) combines rectification and area downsampling for 2× and 2.5× reductions. OpenCV handles other ratios.

For the no-camera test, prepare the additional 288 × 512 model from rectified 16:9 images using the same export command with `--float-only` and a separate output directory. Copy its floating-point ONNX to the Jetson as `models/dp2s_front288.onnx`. The test also uses the 320 × 512 FP16 and selective INT8 engines.

```bash
build-trt/dp2_build models/dp2s_selective.onnx models/dp2s_selective.engine
build-trt/dp2_build models/dp2s_front288.onnx models/dp2s_front288.engine
bash tensorrt/smoke.sh build-trt models
```

The test requires GStreamer with videotestsrc, pngenc, x264enc, mp4mux and Jetson decoding plugins. Each stream produced 100 frames in a five-second synthetic check. Two earlier 120-second FP16 trials on recorded input averaged 18.56–19.51 FPS per stream. This test covers file playback. Live capture and camera synchronization are outside its scope.

## Quantization notes

The [exporter](tensorrt/export_fc1.py) scales the residual stream and folds per-channel factors into LayerNorm and FC1 before quantization. Activations use per-tensor scales and weights use per-output-channel scales. The [builder](tensorrt/src/build.cpp) requests FP32 for the first block's attention scores and softmax to address overflow. Fused attention may obscure internal precision in the engine inspector.

![INT8 sensitivity](docs/figures/sensitivity.png)

With public calibration data, the eight-frame ONNX Runtime CPU study measured **0.844%** median deviation for all 12 FC1s and **0.089%** for blocks 10 and 11 together. Both calibration sets ranked these two blocks lowest for individual error. [How the study differs from the Jetson measurements](docs/quantization.md).

[Run local tests](docs/guide.md#local-tests) · [Contributing](CONTRIBUTING.md) · [Third-party terms](NOTICE.md)

Independent research implementation based on [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2). The upstream model and its derivatives are limited to non-commercial research. Weights and SDKs are excluded.

Original code is licensed under [Apache-2.0](LICENSE). [Model and dataset terms](NOTICE.md) apply separately.
