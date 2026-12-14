# From an RGB frame to a depth measurement

Run commands from the repository root. Both branches use the same RGB normalization, camera conventions and metric definitions. Export on a development machine. Build the runtime against the target SDK.

## Development machine

The tested Python setup used Python 3.12, PyTorch 2.15, ONNX 1.23.2 and timm 1.0.31. Use the [upstream checkout](https://github.com/apple-aiml-research/ml-depth-pro-2) with its demo scripts. Supply your own DP2-S checkpoint. No checkpoint is downloaded by these commands.

```bash
export DP2_SRC=/path/to/ml-depth-pro-2
export DP2_CKPT=/path/to/depthpro2-s-bgcc6f8bg3.pt
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r common/requirements.txt -e "$DP2_SRC"
export OMP_NUM_THREADS=4
```

The tested upstream revision is `aa389cbb0b74341664ed663a0966c859905cd6c0`. Other versions may change model or graph node names.

## Calibration and held-out data

Use rectified, 8-bit color images in JPG, PNG or BMP format. Place frames in a flat directory. Use representative near and far scenes for calibration. Reserve separate scenes for evaluation. Avoid selecting quantized layers on the final test set.

```bash
python common/prepare.py --upstream "$DP2_SRC" --images /path/to/calibration \
  --size 320x512 --out out/cal320
python common/prepare.py --upstream "$DP2_SRC" --images /path/to/held-out \
  --size 320x512 --out out/eval320 --reference "$DP2_CKPT"
```

Use a fresh output directory for each set. The tool preserves aspect ratio and applies area downsampling. The size argument is height × width. For 16:9 input use `288x512` and export a separate model.

| Artifact | Meaning |
|---|---|
| `cal320/*.npy` | One normalized RGB FP32 tensor per file, shape 1 × 3 × H × W, ImageNet mean and standard deviation |
| `eval320/*.png` | Rectified, resized RGB image encoded losslessly |
| `eval320/*.ref` | Raw little-endian H × W float32 inverse depth from the original PyTorch model, before any quantization changes |

Exporters read tensors in filename order and retain the first tensor as the export sample. The calibration set need not fit in memory. Follow the [branch quick start](../README.md) to export and compile.

## Public calibration

If you have no calibration images, use the [TUM RGB-D fr3/cabinet archive](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) with the upstream environment above. Keep [fr1/desk](benchmark.md) separate for evaluation. Start with a fresh `out/cal320` directory.

```bash
mkdir -p out/tum
curl -fL https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_cabinet.tgz \
  -o out/tum/cabinet.tgz
python research/tum.py out/tum/cabinet.tgz out/tum/cabinet --calibration --count 48
python common/prepare.py --upstream "$DP2_SRC" --images out/tum/cabinet/rgb \
  --size 320x512 --out out/cal320
```

Continue with the exporter command in the [quick start](../README.md#quick-start). Skip its initial `common/prepare.py` command. The [sampler](../research/tum.py) selects 48 of 1,147 RGB images by evenly spaced indices after timestamp sorting. It crops rows 40–439 and resizes with area filtering. The dataset is credited in [NOTICE](../NOTICE.md).

This example was tested through host export of the BPU ONNX with 48 compiler calibration inputs and the three TensorRT ONNX graphs. The board measurements use earlier models with separate calibration. For deployment, sample a range of distances and scenes representative of your camera.

## Target device

Requirements include C++17, CMake 3.18+, OpenCV 4 with video I/O, yaml-cpp, and the platform SDK. Copy only the matching model and your own evaluation pairs to the target. Set `RUN` and `MODEL` as shown in the branch quick start.

```bash
# Illustrative only. Substitute the calibrated focal length at the width of the PNG.
FX=256
"$RUN" "$MODEL" out/eval320/000000.png --fx="$FX" --out=out/pred
"$RUN" "$MODEL" out/eval320 --fx="$FX" --eval --report=accuracy.json
"$RUN" "$MODEL" out/eval320/000000.png --fx="$FX" --bench=300 --warmup=30 --report=speed.json
```

Use `--inverse-out=out/raw` to save raw model outputs before depth conversion or ground scaling. On both boards each file is H × W little-endian float32, starting at `000000.bin`. Use a new directory for each run. See the [public RGB-D evaluation](benchmark.md).

### Focal length and output

Use `--fx` with rectified images. Scale the calibrated horizontal focal length in pixels by the width ratio when you resize. For example, 640 px at width 1280 becomes 256 px at width 512. Use the focal length at the width of the file passed to the program. The runtime handles any subsequent resize.

For positive inverse depth, the optical-axis distance in meters is **Z = fx / (W × inverse_depth)**. The runtime writes a 16-bit millimeter PNG and a color preview for each frame with `--out`. A zero in the millimeter PNG marks a nonpositive inverse depth or a distance beyond 65.535 m. Numbering restarts at zero on each run.

For an unrectified image or video, replace `--fx` with `--camera=path/to/camera.yaml`. Supply the original `image_size` as [width, height], the 3 × 3 intrinsic matrix `K`, distortion vector `D`, and optional rectification and projection matrices `R` and `P`. Only use `--height` with a measured camera center height in meters and a valid calibration. It enables ground-based scale correction and obstacle summaries. Ground fitting can fail or reuse an earlier scale.

### Reading the reports

- `--eval` compares raw predictions against FP32 before scale correction. Select pixels by reference depth in the open intervals 0.3–2, 2–6 and 6–20 m. A frame needs 100 reference pixels in a band to contribute to its summary.
- `median_rel` is the median across frames of the per-frame median of |Z / Z₀ − 1|. `p90_rel` aggregates per-frame 90th percentiles the same way. Multiply by 100 for percent. `ratio` tracks scale drift. `nonpositive_in_range` counts nonpositive inverse-depth predictions in the reference bands. A band with zero eligible frames has no error estimate.
- `--bench` reuses one decoded image. `pipeline` includes preprocessing, synchronous inference and depth conversion. Exclude evaluation and file writes when measuring speed. Hardware-specific timings use different boundaries. Use matched input and pipeline conditions when comparing runs.

## Local tests

The Python tests use small in-memory tensors and temporary files. The C++ test exercises metric conversion and error aggregation. Neither requires a checkpoint, camera or accelerator. C++ requires OpenCV and yaml-cpp development packages.

```bash
python -m unittest discover -s tests -v
cmake -S common -B build-host -DCMAKE_BUILD_TYPE=Release
cmake --build build-host -j2
ctest --test-dir build-host --output-on-failure
```
