# From an RGB frame to a depth measurement

Run from the extracted package root. Export on the development host. The compiled C++ runner on the board needs no Python environment.

## Development machine

Use Linux x86-64, Python 3.12 with venv, Git and curl. Read Apple's [code license](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE) and [model license](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL) first. The [setup script](../common/setup_cpu.sh) fetches only the tested upstream snapshot including the demo, creates `.venv`, uses temporary space on the project disk and installs CPU PyTorch before the other export dependencies. It leaves an existing `third_party/ml-depth-pro-2` checkout in place. Skip curl if you already have the specified checkpoint.

```bash
bash common/setup_cpu.sh
source common/activate.sh
curl -fL --retry 3 --retry-all-errors https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-s-bgcc6f8bg3.pt -o models/depthpro2-s-bgcc6f8bg3.pt
```

The [upstream S checkpoint](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/aa389cbb0b74341664ed663a0966c859905cd6c0/README.md) is about 97 MB. We used the complete checkout including the demo at `aa389cbb0b74341664ed663a0966c859905cd6c0`. In each new shell run `source common/activate.sh` to activate the environment and set OMP and MKL to four threads and OpenBLAS to one. Exporters accept `--upstream ../ml-depth-pro-2` and `--checkpoint ../weights/dp2s.pt`.

**Manual install** for an existing virtual environment on Linux x86-64. The CPU setup used PyTorch 2.15.0, torchvision 0.29.2, ONNX 1.23.2 and timm 1.0.32. On other systems install a compatible torch and torchvision build first, then run the second command. Use the thread counts above for the published studies.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
python -m pip install -r common/requirements.txt -e third_party/ml-depth-pro-2
```

## Calibration and held-out data

Use rectified, 8-bit color images in JPG, PNG or BMP format. Place frames in a flat directory. Use representative near and far scenes for calibration. Reserve separate scenes for evaluation. Avoid selecting quantized layers on the final test set.

Place rectified 16:10 calibration images in `data/calibration/`, or use the [public example](#public-calibration) instead.

```bash
python common/prepare.py --images data/calibration --out out/cal320
```

For optional evaluation, put held-out images in `data/evaluation/`. Use `--reference` with the default checkpoint or supply a custom path, e.g. `--reference ../weights/dp2s.pt`.

```bash
python common/prepare.py --images data/evaluation --out out/eval320 --reference
```

Use a fresh output directory for each set. The tool requires matching aspect ratios by default. Add `--crop` to center-crop first and account for the cropped width when scaling focal length. The tool preserves aspect ratio and applies area downsampling. The size argument is height × width. For 16:9 input add `--size 288x512` and export a separate model.

| Artifact | Meaning |
|---|---|
| `cal320/*.npy` | One normalized RGB FP32 tensor per file, shape 1 × 3 × H × W, ImageNet mean and standard deviation |
| `eval320/*.png` | Rectified, resized RGB image encoded losslessly |
| `eval320/*.ref` | Raw little-endian H × W float32 inverse depth from the original PyTorch model, before any quantization changes |

Exporters read tensors in filename order and retain the first tensor as the export sample. The calibration set need not fit in memory. Follow the [branch quick start](../README.md) to export and compile.

## Public calibration

After installing the environment, run this once if you have no calibration images. Skip it if you already ran it from the quick start.

```bash
bash research/prepare_tum.sh calibration
```

The [helper](../research/prepare_tum.sh) downloads [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) fr3/cabinet to `out/tum/cabinet.tgz`. For offline use place the archive there in advance. Allow 484 MiB for the calibration archive and 329 MiB for evaluation. If a download stops, keep the .part file and rerun the same command to resume. The [sampler](../research/tum.py) selects 48 of 1,147 RGB images by evenly spaced indices after timestamp sorting. It crops rows 40–439 and resizes with area filtering. See [data credits](../NOTICE.md).

The outputs are `out/tum/cabinet/rgb/` and `out/cal320/`. Continue with the exporter in the [quick start](../README.md#quick-start). Reserve [fr1/desk](benchmark.md) for evaluation. Use empty output directories when repeating a run. For a TLS connection failure try curl with `-4` and check that the archive is complete. To rebuild just the tensors, run the following and update the exporter path accordingly.

```bash
python common/prepare.py --images out/tum/cabinet/rgb --out out/cal320-new
```

## Compiling for the target

**RDK S100P**. Obtain the S100/S600 CPU image `registry.d-robotics.cc/deliver/ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0` from D-Robotics. Allow 20 GiB of available memory. The host build took about 73 minutes. Inspect `out/bpu320/hb_compile.log` for progress. If a Reshape warning is followed by `Reset batch_size=1`, verify that calibration resumes. The final 100% progress mark preceded completion by about five minutes. Wait for `The hb_compile completes running.` before copying the HBM.

**Jetson Orin Nano**. Transfer the ONNX files and build engines on the target with its own CUDA and TensorRT stack. Allow 3–4 minutes per engine. Check the layer report for INT8 execution and keep FP16 as the baseline. An ONNX file with quantization nodes alone cannot confirm which kernels the GPU used.

## Target device

Build the [branch runtime](../README.md#quick-start) with CMake 3.18+, C++17, OpenCV 4 with video I/O, yaml-cpp and the platform SDK. Use the project root as the working directory. The C++ runner loads the following model when you omit its path.

| Platform | Default model |
|---|---|
| RDK S100P | `models/depthpro2-s_320x512_int16_nashm.hbm` |
| Jetson | `models/dp2s_float.engine` |

Run one synthetic image through the actual model. The two PNGs in `out/demo/` verify the pipeline without measuring accuracy.

```bash
./build/dp2_run --demo
```

To use a different model, put its path before the input. This example uses a selective INT8 engine on Jetson. The same syntax accepts an HBM on S100P.

```bash
./build/dp2_run models/dp2s_selective.engine image.png --fx=420 --out=out/int8
```

For evaluation, copy `out/eval320/` to the same relative path on the board. Replace 420 with the calibrated focal length at the PNG width.

**Predict one frame**

```bash
./build/dp2_run out/eval320/000000.png --fx=420 --out=out/pred
```

**Compare against FP32**

```bash
./build/dp2_run out/eval320 --fx=420 --eval --report=accuracy.json
```

**Benchmark one decoded frame**

```bash
./build/dp2_run out/eval320/000000.png --fx=420 --bench=300 --warmup=30 --report=speed.json
```

Use `--inverse-out=out/raw` to save raw model outputs before depth conversion or ground scaling. On both boards each file is H × W little-endian float32, starting at `000000.bin`. Use a new directory for each run. See the [public RGB-D evaluation](benchmark.md).

### Focal length and output

Use `--fx` with rectified images. Scale the calibrated horizontal focal length in pixels by the width ratio when you resize. For example, 640 px at width 1280 becomes 256 px at width 512. Use the focal length at the width of the file passed to the program. The runtime handles any subsequent resize.

For positive inverse depth, the optical-axis distance in meters is **Z = fx / (W × inverse_depth)**. The runtime writes a 16-bit millimeter PNG and a color preview for each frame with `--out`. A zero in the millimeter PNG marks a nonpositive inverse depth or a distance beyond 65.535 m. Numbering restarts at zero on each run.

For an unrectified image or video, replace `--fx` with `--camera=cam.yaml`. Supply the original `image_size` as [width, height], the 3 × 3 intrinsic matrix `K`, distortion vector `D`, and optional rectification and projection matrices `R` and `P`. Only use `--height` with a measured camera center height in meters and a valid calibration. It enables ground-based scale correction and obstacle summaries. Ground fitting can fail or reuse an earlier scale.

### Cameras and streams

Follow [target device setup](#target-device) first. Run any one example below with your own camera files, URL or footage.

**Camera snapshot**

```bash
./build/dp2_run 0 --camera=cam.yaml --crop --frames=1 --out=out/snapshot
```

**Camera recording**

```bash
./build/dp2_run /dev/video0 --camera=cam.yaml --crop --video-out=out/camera.mp4
```

**Record 300 frames from RTSP**

```bash
./build/dp2_run 'rtsp://camera.example:554/live' --camera=network.yaml --crop --frames=300 --video-out=out/network.avi
```

**Rectified video to PNGs and MP4**. Replace 420 with the focal length of your input footage.

```bash
./build/dp2_run input.mp4 --fx=420 --crop --out=out/frames --video-out=out/depth.mp4
```

**Sorted image sequence to AVI**. Use the focal length of your images.

```bash
./build/dp2_run frames/ --fx=420 --crop --video-out=out/sequence.avi --fps=15
```

An index such as `0`, a device node or a path under `/dev/v4l/` opens a V4L2 camera. The runner requests the calibration resolution from the device. For network input, replace the example address with the full RTSP URL supported by your OpenCV backend. Use the calibration of the actual frame delivered to the runner. This example illustrates the file format only.

```yaml
image_size: [1280, 720]
K: [[720, 0, 640], [0, 720, 360], [0, 0, 1]]
D: [0, 0, 0, 0, 0]
```

The model and source must share an aspect ratio by default. With `--crop`, the runner center-crops after rectification and adjusts both focal length and principal point. A 1280×720 source loses 64 columns on each side before resizing to 512×320. A focal length of 720 px becomes 320 px. Use a 512×288 model to retain the full 16:9 view.

- Combine `--out`, `--video-out` and `--stream-out` as needed. All outputs use the model resolution. Use the 16-bit PNGs for measurements. Video and streams carry color previews.
- MP4 uses mp4v and AVI uses MJPG. Check OpenCV encoder support on the board. Press Ctrl+C to finish recording after the current read returns.
- `--fps` sets the nominal output rate. The default is the input rate or 30 when unknown. Each processed frame is written once, so playback duration can differ from capture time. For a single snapshot use `--frames=1`.

### GStreamer input and output

Use OpenCV with GStreamer enabled and the appropriate plugins. A custom source starts with `gst:` and delivers 8-bit BGR to `appsink`. This allows camera-specific plugins and hardware decoders. A custom output pipeline starts with `appsrc`.

Start an RTP/JPEG receiver on a machine with a display. The sender below uses loopback. Change its `host` to the receiver address for a remote display.

```bash
gst-launch-1.0 -q udpsrc port=5004 \
  caps="application/x-rtp,media=video,clock-rate=90000,encoding-name=JPEG,payload=26" \
  ! rtpjpegdepay ! jpegdec ! videoconvert ! autovideosink sync=false
```

On the board, try a synthetic source with an illustrative focal length, then use the camera with its own calibration.

```bash
./build/dp2_run 'gst:videotestsrc is-live=true ! video/x-raw,format=BGR,width=512,height=320,framerate=20/1 ! appsink max-buffers=1 drop=true sync=false' \
  --fx=320 --frames=100 --video-out=out/live.mp4 \
  --stream-out='appsrc ! videoconvert ! video/x-raw,format=I420 ! jpegenc ! rtpjpegpay ! udpsink host=127.0.0.1 port=5004 sync=false'
```

Or stream directly from a camera.

```bash
./build/dp2_run 0 --camera=cam.yaml --crop \
  --stream-out='appsrc ! videoconvert ! video/x-raw,format=I420 ! jpegenc ! rtpjpegpay ! udpsink host=127.0.0.1 port=5004 sync=false'
```

To ingest RGB footage from an RTP/JPEG camera, match the following port and caps to the sender.

```bash
./build/dp2_run 'gst:udpsrc port=5006 caps="application/x-rtp,media=video,clock-rate=90000,encoding-name=JPEG,payload=26" ! rtpjpegdepay ! jpegdec ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false' \
  --camera=network.yaml --crop --video-out=out/received.avi
```

### Reading the reports

- `--eval` compares raw predictions against FP32 before scale correction. Select pixels by reference depth in the open intervals 0.3–2, 2–6 and 6–20 m. A frame needs 100 reference pixels in a band to contribute to its summary.
- `median_rel` is the median across frames of the per-frame median of |Z / Z₀ − 1|. `p90_rel` aggregates per-frame 90th percentiles the same way. Multiply by 100 for percent. `ratio` tracks scale drift. `nonpositive_in_range` counts nonpositive inverse-depth predictions in the reference bands. A band with zero eligible frames has no error estimate.
- `--bench` reuses one decoded image. `pipeline` includes preprocessing, synchronous inference and depth conversion. Exclude evaluation and file writes when measuring speed. Hardware-specific timings use different boundaries. Use matched input and pipeline conditions when comparing runs.

## Local tests

The Python tests use small in-memory tensors and temporary files. Host tests cover metric conversion, camera geometry and the C++ media path with a test engine. They require OpenCV and yaml-cpp development packages, Python 3 with NumPy and OpenCV, and MJPG and mp4v support. No checkpoint, camera or accelerator is required.

```bash
python -m unittest discover -s tests -v
cmake -S common -B build-host -DCMAKE_BUILD_TYPE=Release
cmake --build build-host -j2
ctest --test-dir build-host --output-on-failure
# With GStreamer base and good plugins
python3 common/tests/media.py build-host/test_runner --gst
```
