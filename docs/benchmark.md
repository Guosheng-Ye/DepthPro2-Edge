# Public RGB-D evaluation

[简体中文](benchmark.zh-CN.md) · [Back to deployment](../README.md) · [Full precision results](results/tum.json)

**One scene, 48 paired frames, 320 × 512.** We ran the same RGB files through unmodified PyTorch FP32 and four device models. The two selected INT8 layers track FP32 more closely than all twelve. Their sensor errors are nearly identical in this scene.

![Frame 14, RGB, Kinect depth and four predictions on one scale](figures/desk.png)

Frame 14 from the [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), Sturm et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cropped and resized. All depth panels use the same 0.5–4.5 m color range. Gray marks missing returns. The plot clips colors only. See [timestamps and credit](../NOTICE.md).

## What the numbers mean

| Model | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | Median vs FP32 ↓ |
|---|---:|---:|---:|---:|
| PyTorch FP32 | 0.1397 | 0.2139 | 86.50% | — |
| RDK S100P · INT16 | 0.1668 | 0.2506 | 77.33% | 2.345% |
| Orin Nano · FP16 | 0.1401 | 0.2142 | 86.27% | 0.098% |
| Orin Nano · INT8 FC1 10 + 11 | 0.1404 | 0.2145 | 86.28% | 0.206% |
| Orin Nano · INT8 FC1 0–11 | 0.1403 | 0.2143 | 86.39% | 0.731% |

- **Kinect reference.** Use the same 0.3–5 m registered sensor mask for every model, covering 6,555,667 pixels in total. For prediction Z and sensor depth D, compute mean `|Z − D| / D`, root mean square error in meters, and the fraction satisfying `D / 1.25 < Z < 1.25 × D`. Average each metric over frames with equal frame weights. Nonpositive inverse depths become zero and remain in the score. None occurred in this run.
- **FP32 reference.** Use a separate mask where the FP32 depth F is 0.3–5 m. Take the median of `|Z / F − 1|` per frame and the median across frames. This includes effects of graph rewrites, precision and runtime. It does not depend on Kinect coverage.
- **Scope.** Results come from a single indoor sequence with correlated frames, sensor holes and time offsets. No scale fitting, ground correction or prediction clipping. The C++ binaries were rebuilt and used existing 320 × 512 models calibrated separately with 71 private frames. The public inputs and scoring are reproducible. Recalibration on other images can change the numbers. These file runs do not measure live camera throughput.

## 1. Prepare on the host

Follow [host setup](guide.md#development-machine). Use OpenCV 4.5.1 or newer and fresh output directories. For calibration use another scene such as [fr3/cabinet](guide.md#public-calibration).

```bash
mkdir -p out/tum
curl -fL https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz \
  -o out/tum/desk.tgz
python research/tum.py out/tum/desk.tgz out/tum/data --count 48
python common/prepare.py --images out/tum/data/rgb --out out/tum/fp32 --reference
```

The [sampler](../research/tum.py) pairs mutually nearest RGB and depth timestamps within 10 ms and picks 48 evenly spaced indices in time order. Median gap 7.1325 ms, maximum 9.980 ms. See `out/tum/data/pairs.json` for the original file names.

Both streams use rows 40–439 of the registered 640 × 480 images. Resize to 512 × 320 with area filtering for RGB and exact nearest neighbor for depth. Keep the existing registration. Following [TUM's file format](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats), use the default 525 px focal length scaled by 512/640 to 420 px and divide 16-bit sensor values by 5000 to obtain meters. Zero means missing depth.

## 2. Run on the target

Build the [branch runtime and models](../README.md). Copy only `out/tum/data/rgb` to the same relative path on the target. Use the commands for your board below. Each TensorRT command works independently.

**RDK S100P**

```bash
./build/dp2_run out/tum/data/rgb --fx=420 --warmup=2 --inverse-out=out/tum/pred/bpu
```

**Orin Nano** · Build the three engines on the Jetson with `dp2_build` using the matching ONNX base names. The selective engine uses FC1 blocks 10 and 11.

```bash
./build/dp2_run models/dp2s_float.engine out/tum/data/rgb \
  --fx=420 --warmup=2 --inverse-out=out/tum/pred/float
```

```bash
./build/dp2_run models/dp2s_selective.engine out/tum/data/rgb \
  --fx=420 --warmup=2 --inverse-out=out/tum/pred/selective
```

```bash
./build/dp2_run models/dp2s_fc1_qdq.engine out/tum/data/rgb \
  --fx=420 --warmup=2 --inverse-out=out/tum/pred/fc1_qdq
```

Each folder should contain 48 files from `000000.bin` to `000047.bin`. Return those folders to `out/tum/pred/` on the host. Each file is the raw 320 × 512 little-endian float32 inverse depth. The [scorer](../research/score.py) converts positive predictions using `Z = 420 / (512 × inverse_depth)`.

## 3. Score and plot on the host

With one model, replace the brace expansion below with a single folder, e.g. `out/tum/pred/float`. The FP32 row is always included.

```bash
python research/score.py out/tum/data out/tum/fp32 \
  out/tum/pred/{bpu,float,selective,fc1_qdq} --out out/tum/scores.json
```

The [comparison plot](../research/plot.py) needs the `bpu`, `float` and `selective` directories. Frame 14 was chosen for its desk edges and monitors. All 48 frames contribute to the table.

```bash
python -m pip install 'matplotlib>=3.6'
python research/plot.py out/tum/data out/tum/fp32 out/tum/pred --frame 14 --out out/tum/desk.png
```
