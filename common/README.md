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
