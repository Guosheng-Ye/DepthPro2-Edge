# Public RGB-D evaluation

[简体中文](benchmark.zh-CN.md) · [Deployment](../README.md) · [Scores](results/tum.json)

**Calibration and evaluation use separate scenes.** We built new models with 48 fr3/cabinet frames and evaluated 48 RGB and registered depth pairs from fr1/desk. INT16 ran in the OE x86 simulator using the compiled HBM. TensorRT ran on an Orin Nano 8 GB.

![Frame 14, RGB input, registered depth and four predictions](figures/desk.png)

Frame 14 from [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), Sturm et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cropped and resized with a shared 0.5–4.5 m color scale. Gray marks missing returns. Only the display clips colors. [Credit and timestamps](../NOTICE.md)

| Model and execution | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | Median vs FP32 ↓ |
|---|---:|---:|---:|---:|
| PyTorch FP32 | 0.13973 | 0.21393 | 86.50% | — |
| INT16 HBM · OE x86 SIM | 0.15375 | 0.24104 | 82.02% | 2.056% |
| Orin Nano · FP16 | 0.14015 | 0.21424 | 86.27% | 0.098% |
| Orin Nano · INT8 FC1 10 + 11 | 0.14019 | 0.21515 | 86.36% | 0.185% |
| Orin Nano · INT8 FC1 0–11 | 0.14180 | 0.21824 | 85.77% | 0.874% |

The first three columns use 6,555,667 valid Kinect pixels in 0.3–5 m. Compute mean absolute relative error, RMS error and the fraction of depth ratios strictly between 1/1.25 and 1.25 per frame, then average frames equally. Nonpositive inverse depth counts as zero meters. The last column uses a separate 0.3–5 m mask on FP32 depths and takes the median of per-frame medians of `abs(Z / Z_FP32 − 1)`. No scale fitting or ground correction.

One indoor sequence gives no evidence about 6–20 m accuracy or device speed. The [historical measurements](results/tum-legacy.json) used 71 private calibration images and device models. S100P deviation there was 2.345%. Both calibration and execution changed.

## 1. Prepare the evaluation frames on the host

First build the model using public calibration in the [quick start](../README.md#quick-start). The [helper](../research/prepare_tum.sh) downloads a separate sequence or uses an existing `out/tum/desk.tgz`. Run it once.

```bash
source common/activate.sh
bash research/prepare_tum.sh evaluation
```

The sampler keeps mutual nearest timestamps within 10 ms and takes 48 uniformly spaced pairs. Median gap was 7.1325 ms and maximum 9.980 ms. It crops rows 40–439 and uses area interpolation for RGB and exact nearest neighbors for depth. Focal length scales from 525 px by 512/640 to 420 px. Divide raw depth by 5000 for meters. Zero marks missing depth. See `out/tum/data/pairs.json` for timestamps and `out/tum/fp32` for unmodified PyTorch references.

## 2. Evaluate on Jetson

On the host replace `jetson` with your SSH destination. Send only RGB images. These commands assume the board package was extracted in the user's home directory.

```bash
ssh jetson 'mkdir -p ~/depthpro2-tensorrt/out/tum/data'
scp -r out/tum/data/rgb jetson:depthpro2-tensorrt/out/tum/data/
```

In the package root on the board run the following.

```bash
./build/dp2_run out/tum/data/rgb --fx=420 --warmup=2 --inverse-out=out/tum/pred/float
```

**Optional INT8 runs.** Build the corresponding engines in the quick start first. The inspector identifies matrix multiplications that use INT8 inputs and weights.

```bash
./build/dp2_run models/dp2s_selective.engine out/tum/data/rgb --fx=420 --warmup=2 --inverse-out=out/tum/pred/selective --layers=selective.json
./build/dp2_run models/dp2s_fc1_qdq.engine out/tum/data/rgb --fx=420 --warmup=2 --inverse-out=out/tum/pred/fc1_qdq --layers=fc1_qdq.json
```

Back on the host, retrieve predictions and score them. Each directory contains `000000.bin` through `000047.bin` with 320×512 little-endian float32 inverse depths.

```bash
mkdir -p out/tum/pred
scp -r jetson:depthpro2-tensorrt/out/tum/pred/. out/tum/pred/
python research/score.py out/tum/data out/tum/fp32 out/tum/pred/float --out out/tum/float.json
```

If you ran all three engines, compare them in one report.

```bash
python research/score.py out/tum/data out/tum/fp32 out/tum/pred/float out/tum/pred/selective out/tum/pred/fc1_qdq --out out/tum/scores.json
```

## 3. Plot on the host

[Plotting](../research/plot.py) automatically includes available predictions for the selected frame. Reserve `bpu` for board runs and `hbm` for simulation. Append `--models float` to show just that result.

```bash
python -m pip install 'matplotlib>=3.6'
python research/plot.py out/tum/data out/tum/fp32 out/tum/pred --frame 14 --out out/tum/desk.png
```
