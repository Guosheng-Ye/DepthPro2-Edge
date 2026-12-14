# 共用输入、C++ 推理和评测

下列命令从仓库或解压后的顶层目录执行。输入尺寸写作 H×W。测试使用 Python 3.12、PyTorch 2.15、ONNX 1.23.2 和 timm 1.0.31。导出需要完整的 [Apple 上游源码](https://github.com/apple-aiml-research/ml-depth-pro-2)，测试版本为 `aa389cbb0b74341664ed663a0966c859905cd6c0`。准备本地 DP2-S 权重，使用前阅读上游的[代码许可](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE)和[模型许可](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL)。

## 在开发机准备数据

```bash
export DP2_SRC=/path/to/ml-depth-pro-2
export DP2_CKPT=/path/to/depthpro2-s-bgcc6f8bg3.pt
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r common/requirements.txt -e "$DP2_SRC"
export OMP_NUM_THREADS=4

# 校准集与留出集使用不同的图像。每个目录内图像的宽高比要与模型相同。
python common/prepare.py --upstream "$DP2_SRC" --images /path/to/rectified-calibration \
  --size 320x512 --out out/cal320
python common/prepare.py --upstream "$DP2_SRC" --images /path/to/rectified-evaluation \
  --size 320x512 --out out/eval320 --reference "$DP2_CKPT"
```

输入为预先去畸变、已校正的 JPG、PNG 或 BMP。按文件名排序，OpenCV INTER_AREA 缩放。选择多场景、多距离的校准帧。若有不同焦距或相机，留出集应按相机和分辨率分目录。

- `cal320/*.npy` 为单帧 `[1,3,320,512]` float32，RGB、ImageNet 归一化。已有符合格式的文件可直接复用。导出器按文件名顺序逐帧读取校准数据。
- `eval320/` 中每对 `.png`、`.ref` 对应同一帧。`.ref` 是未经任何改写的原始 PyTorch FP32 逆深度，小端 float32，连续 H×W、无文件头。校准与评测分开存放。
- 16∶9 画面将 `--size` 改为 `288x512`，为每种尺寸分别指定输出目录并导出对应模型。脚本拒绝拉伸图像。

## 公开校准样例

没有自己的校准图时，可以使用 [TUM RGB-D fr3/cabinet](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)。先按上文设置开发机环境和权重路径，跳过原来使用自有图像的两条命令。使用新的 `out/cal320` 目录，另留 [fr1/desk](../docs/benchmark.zh-CN.md) 做评测。

```bash
mkdir -p out/tum
curl -fL https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_cabinet.tgz \
  -o out/tum/cabinet.tgz
python research/tum.py out/tum/cabinet.tgz out/tum/cabinet --calibration --count 48
python common/prepare.py --upstream "$DP2_SRC" --images out/tum/cabinet/rgb \
  --size 320x512 --out out/cal320
```

接下来从[首页](../README.zh-CN.md)的模型导出命令开始，无需重复准备校准数据。[采样脚本](../research/tum.py)将 1,147 张 RGB 图按时间戳排序后等间隔取 48 张，裁取第 40–439 行后用区域插值缩放。数据署名见[许可说明](../NOTICE.md)。

此样例已在开发机导出 BPU ONNX 和 48 份编译器校准输入，以及三份 TensorRT ONNX。板端评测沿用了此前独立校准的模型。实际使用时，建议准备与目标相机、距离和场景分布匹配的校准数据。

## 板端运行

板端需要 CMake 3.18 以上、C++17、OpenCV 4 开发库、yaml-cpp 和对应硬件 SDK。无需 Python 推理环境。按后端说明编译后，在同一终端设好 `RUN` 和 `MODEL`。为复测精度，将自己生成的 `out/eval320` 放在板端相同相对路径。

```bash
# 仅用于演示。请替换成已校正图在当前宽度下的水平焦距，单位为像素。
FX=256
"$RUN" "$MODEL" out/eval320/000000.png --fx="$FX" --out=out/pred
"$RUN" "$MODEL" out/eval320 --fx="$FX" --eval --report=accuracy.json
"$RUN" "$MODEL" out/eval320/000000.png --fx="$FX" --bench=300 --warmup=30 --report=speed.json
```

- `--fx` 适用于已校正的输入文件。原图宽度为 W₀，缩小到 W 后焦距为 fx₀ × W / W₀。评测目录里图片已经缩小，应填缩小后的值。输入原始未校正图像或视频时，改用 `--camera=/path/to/camera.yaml`。两种参数不能同时使用。
- 标定文件顶层包含 `image_size`（宽、高）、3×3 的 `K` 和畸变系数 `D`，可带 `R` 和校正投影矩阵 `P`。只有同时指定 `--camera`、`--height`（实测光心离地高度，米）时才做地面尺度校正和障碍统计。默认不假定相机高度。
- 正逆深度像素的深度为 `Z = fx / (W × inverse_depth)`，单位米，沿相机光轴。`--out` 保存毫米深度和伪彩色 PNG。非正逆深度或超出 65.535 m 的像素在毫米图中记为 0。每次写入从编号 000000 开始，请使用不同的输出目录。
- `--inverse-out=out/raw` 从 `000000.bin` 开始逐帧写出模型原始逆深度。两块板都使用小端 float32，连续 H×W、无文件头。新建空目录存放每次输出。见 [TUM RGB-D 公开评测](../docs/benchmark.zh-CN.md)。
- `--eval` 依据参考深度分为 0.3–2、2–6、6–20 m。每帧每段至少 100 个参考像素，先算像素绝对相对误差的中位数和 P90，再分别取跨帧中位数。报告中的 `median_rel` 和 `p90_rel` 乘 100 得到百分数。`nonpositive_in_range` 统计有效参考段内的非正预测数。分段帧数为 0 表示该段没有可报告样本。此处衡量转换偏差，物理测距还需要独立真值。
- `--bench` 重复一张已解码图片，`pipeline` 包含前处理、推理和深度换算。BPU 的 `bpu` 字段是同步调用墙钟时间，含拷贝和缓存操作。TensorRT 的 `gpu` 字段用 CUDA Event 测量推理执行时间。跨平台比较应使用相同的输入、工作负载和计时区间。

## 相机与流媒体

两个平台使用同一个 C++17 程序 `dp2_run`。先按本分支的快速开始设置 `RUN` 和 `MODEL`。以下参数适用于开发分支，v0.1.0 的源码包早于本次更新。

| 输入 | 第二个位置参数 | 用法 |
|---|---|---|
| Linux 相机 | `0`、`/dev/video0` 或 `/dev/v4l/by-id/…` | 通过 V4L2 打开。使用标定文件时会向设备请求标定分辨率 |
| 网络相机 | `"$RTSP_URL"` | 将变量设为设备的完整 RTSP 地址。由 OpenCV 的视频后端解码 |
| 自定义视频源 | `'gst:… ! appsink'` | 通过 GStreamer 提供 8 位 BGR 帧，适合厂商相机插件、硬件解码和 RTP |
| 单图或目录 | `frame.png` 或 `frames/` | JPG、PNG、BMP。目录按文件名排序 |
| 本地录像 | `input.mp4` | 使用 OpenCV 已安装的解码器，默认读到文件结束 |

```bash
# 在 0 号相机上取一帧并保存两种 PNG
"$RUN" "$MODEL" 0 --camera=cam.yaml --crop --frames=1 --out=out/snapshot

# 从设备或网络相机录像
"$RUN" "$MODEL" /dev/video0 --camera=cam.yaml --crop --video-out=out/camera.mp4
"$RUN" "$MODEL" "$RTSP_URL" --camera=network.yaml --crop --frames=300 --video-out=out/network.avi

# 已校正的视频和图片目录。FX 是各自输入宽度下的水平焦距
"$RUN" "$MODEL" input.mp4 --fx="$FX" --crop --out=out/frames --video-out=out/depth.mp4
"$RUN" "$MODEL" frames/ --fx="$FX" --crop --video-out=out/sequence.avi --fps=15
```

未校正的输入请使用自己的标定文件，下面仅展示格式。实际帧尺寸必须与标定分辨率一致。已经校正的图像使用 `--fx`，无需重复校正。

```yaml
image_size: [1280, 720]
K: [[720, 0, 640], [0, 720, 360], [0, 0, 1]]
D: [0, 0, 0, 0, 0]
```

默认保留完整视野，要求输入和模型宽高比一致。可选 `--crop` 在校正后居中裁剪，再按模型尺寸缩放，同时更新焦距和主点。例如 1280×720 送入 512×320 时，左右各裁 64 像素，原焦距 720 px 换算为 320 px。需要完整的 16∶9 视野时请导出 512×288 模型。

### 输出选择

- `--out=目录` 保存可测量的 16 位毫米 PNG 和伪彩 PNG。连续写图会增加磁盘占用，抓拍可加 `--frames=1`。
- `--video-out=文件` 录制伪彩深度视频。MP4 使用 mp4v，AVI 使用 MJPG。具体可用性取决于 OpenCV 编码器。按 Ctrl+C 结束采集，程序在读取返回后封装视频。
- `--stream-out='appsrc ! …'` 推送伪彩深度画面。可以和写图、录像同时使用。输出均为模型尺寸。需要逐像素距离时读取毫米图，压缩视频用于观看。
- `--fps` 设置录像和推流的标称帧率，默认采用输入报告的帧率，未知时为 30。采集速度和推理吞吐由设备决定。每个处理完成的帧写一次，低吞吐时录像时长可能短于实际采集时间。

### GStreamer 取流与推流

需要启用了 GStreamer 的 OpenCV 和管线所用插件。先在带显示器的接收端运行下列命令。示例使用 RTP/JPEG，同机验证时使用回环地址，跨机时将发送端的 `host` 改为接收端地址。

```bash
gst-launch-1.0 -q udpsrc port=5004 \
  caps="application/x-rtp,media=video,clock-rate=90000,encoding-name=JPEG,payload=26" \
  ! rtpjpegdepay ! jpegdec ! videoconvert ! autovideosink sync=false
```

板端发送深度流，同时保存录像。将 `SOURCE` 换成相机编号或 RTSP 地址即可切换输入。下方合成源和示例焦距仅用于检查链路。

```bash
SOURCE='gst:videotestsrc is-live=true ! video/x-raw,format=BGR,width=512,height=320,framerate=20/1 ! appsink max-buffers=1 drop=true sync=false'
SINK='appsrc ! videoconvert ! video/x-raw,format=I420 ! jpegenc ! rtpjpegpay ! udpsink host=127.0.0.1 port=5004 sync=false'
"$RUN" "$MODEL" "$SOURCE" --fx=320 --frames=100 --stream-out="$SINK" --video-out=out/live.mp4
"$RUN" "$MODEL" 0 --camera=cam.yaml --crop --stream-out="$SINK"
```

若上游相机发送 RTP/JPEG **原始彩色画面**，用下面的管线接收后再估深。按实际格式调整端口和 caps。

```bash
SOURCE='gst:udpsrc port=5006 caps="application/x-rtp,media=video,clock-rate=90000,encoding-name=JPEG,payload=26" ! rtpjpegdepay ! jpegdec ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false'
"$RUN" "$MODEL" "$SOURCE" --camera=network.yaml --crop --video-out=out/received.avi
```
