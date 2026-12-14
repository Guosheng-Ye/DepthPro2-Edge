# Jetson Orin Nano · TensorRT

维护范围包括 DP2-S 残差缩放、FC1 量化选层、TensorRT 引擎构建、C++ 相机取流、图片和视频处理。只需本目录和同级 `common/`。从解压后的顶层目录执行命令。默认推荐 FP16 混合精度，INT8 用于精度和性能对照。

## 1. 在开发机导出

按[共用说明](../common/README.md)准备环境和 320×512 校准目录 `out/cal320/`。如果已按首页导出，可跳过此命令。

```bash
python tensorrt/export_fc1.py --calib out/cal320 --out out/trt320 --keep 10 11
```

按[首页](../README.zh-CN.md#快速开始)传输 320×512 的 ONNX。仅在需要 16∶9 全视场或第 4 节自测时，再准备以下模型。这里从公开校准图上下各裁掉 16 行。自有 16∶9 图像直接换成对应图片目录即可。将 `jetson` 换成实际 SSH 目标。

```bash
python common/prepare.py --images out/tum/cabinet/rgb --size 288x512 --crop --out out/cal288
python tensorrt/export_fc1.py --calib out/cal288 --out out/trt288 --float-only
mv out/trt288/dp2s_float.onnx out/trt288/dp2s_front288.onnx
scp out/trt288/dp2s_front288.onnx jetson:depthpro2-tensorrt/models/
```

| 模型 | 处理方式 |
|---|---|
| `dp2s_float` | 320×512 浮点图，使用上游残差缩放，前四帧估计峰值，目标 64 |
| `dp2s_fc1_qdq` | 12 个编码器块的 FC1 引入显式 INT8 Q/DQ，激活按张量、权重按输出通道 |
| `dp2s_selective` | 只保留第 10、11 块 FC1 的激活和权重量化，编号从 0 开始 |
| `dp2s_front288` | 288×512 前视浮点图，使用所给校准帧估计残差峰值 |

[导出器](export_fc1.py)将输入通道缩放折入相邻的 LayerNorm 和 FC1 权重。[选层脚本](select_fc1.py)从原始 Q/DQ 图移除未选择层的量化节点，保留已折叠的通道缩放。请使用未经第三方优化的原始导出图。选择量化层时应预留未参与调参的场景。

## 2. 在 Jetson 构建

已测试 JetPack 6.2.1、TensorRT 10.3、CUDA 12.6、OpenCV 4.8。编译需要 TensorRT、ONNX Parser、CUDA 开发库、nvcc 和[共用依赖](../common/README.md)。将上一步的 ONNX 放到目标板 `models/`，只构建需要的引擎。

```bash
cmake -S tensorrt -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build -j1
./build/dp2_build models/dp2s_float.onnx models/dp2s_float.engine
./build/dp2_run --demo
```

默认模型为 `models/dp2s_float.engine`。在 `out/demo/` 查看两张 PNG。从 `Layers=` 到 `Saved` 约需 3–4 分钟，中间可能没有新日志。可选 INT8 对照需要以下两种引擎。

```bash
./build/dp2_build models/dp2s_selective.onnx models/dp2s_selective.engine
./build/dp2_build models/dp2s_fc1_qdq.onnx models/dp2s_fc1_qdq.engine
```

另有 16∶9 模型时，执行以下命令。

```bash
./build/dp2_build models/dp2s_front288.onnx models/dp2s_front288.engine
```

[构建器](src/build.cpp)允许 FP16，要求编码器第 0 块注意力 QKᵀ 和 Softmax 使用 FP32，以应对溢出。融合后引擎检查器只能展示部分边界精度。使用 `--layers=layers.json` 输出实际层信息，检查采用 INT8 的 GEMM。单路输入图像、视频、数值评测和测速见[共用说明](../common/README.md)。

## 3. 相机、流媒体与录像

`dp2_run` 支持 V4L2 相机、RTSP、GStreamer、图片和本地视频。根据需要组合 `--out`、`--video-out` 和 `--stream-out`。[命令与标定文件示例](../common/README.md#相机与流媒体)

Jetson 的 CSI 相机可通过相应的驱动和 GStreamer 插件接入。以下为使用 Argus 的管线示例，请按传感器支持的模式和标定文件设置分辨率与帧率。

```bash
./build/dp2_run 'gst:nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink max-buffers=1 drop=true sync=false' \
  --camera=cam.yaml --crop --frames=300 --video-out=out/csi.mp4
```

## 4. 可选的合成数据自测

这项测试需要 `dp2s_float`、`dp2s_selective` 和 `dp2s_front288` 三个引擎。只有 FP16 引擎时，使用 `./build/dp2_run --demo` 即可。

```bash
bash tensorrt/smoke.sh build models
```

[自测脚本](smoke.sh)使用 GStreamer 的 videotestsrc、pngenc、x264enc 和 mp4mux 生成测试图与三路合成 H.264 录像。先运行单路 FP16 和两层 INT8，再用 FP16 回放三路，临时文件自动清理。此测试用于验证程序能否完成解码、前处理、推理、深度换算和统计输出。

## 5. 可选的多路回放基准

在 `data/clips/` 准备 `left.mp4`、`right.mp4`、`front.mp4` 以及同名标定 YAML。每路内参格式见[共用说明](../common/README.md)，有实测高度时可增加顶层字段 `camera_height_m`。左右视频对应 320×512 引擎，前视对应 288×512 引擎。末尾两个数字表示计时秒数与每路投喂速率，另有 2 秒预热。120 秒、20 FPS 时每路至少 2440 帧。

```bash
./build/dp2_three models/dp2s_float.engine models/dp2s_front288.engine \
  data/clips 120 20 replay.json
```

[三路程序](src/three.cpp)使用独立的 nvv4l2decoder、nvvidconv、TensorRT 执行上下文和 CUDA 流。每路仅保留最新待处理帧。原图缩小 2 或 2.5 倍时用 [CUDA 处理](src/rectify.cu)，其余比例用 OpenCV。配置 `-DDP2_CUDA_RECTIFY=OFF` 可关闭 CUDA 前处理。报告包含深度输出 FPS、最低滑动一秒帧数、延迟、队列替换次数及首帧 CUDA 与 OpenCV 最大像素差。延迟从计划读取时刻计算到深度输出。

## 验证记录

v0.2.0 采用[公开校准与评测结果](../docs/benchmark.zh-CN.md)。Orin Nano 8GB 上的[引擎层信息摘要](../docs/results/jetson-int8.json)显示，FP16 混合精度、选层 INT8、全部 FC1 INT8 分别有 0、2、12 个 FC1 使用 INT8 数据和权重。

v0.1.2 已在 Orin Nano 8GB 上重新编译。内置自测、默认 FP16 模型、显式选层 INT8 模型和合成视频录制均已跑通。同一输入使用默认和显式 FP16 路径时，两种 PNG 输出逐字节一致。

在 Orin Nano 8GB 上，`dp2_run` 使用现有 FP16 引擎从 1280×720 GStreamer 合成实时源取 12 帧，校正并裁剪至 512×320，同时保存毫米图、伪彩图和 MP4。RTP/JPEG 回环接收 12 帧并与伪彩图对照。另测了直接读取合成 RTSP 流 6 帧、RTP/JPEG 取流 8 帧、单图推理和选层 INT8 读 MP4 写 AVI。两种录像均已解码回读。这些短测检查输入输出功能，未连接实体 USB 或 CSI 相机。

2026-12-14 在 Orin Nano 8GB 实机从整理后的源码编译了三个 C++ 程序，复用现有引擎验证单路 FP16 和两层 INT8。5 秒合成回放每路输出 100 帧，队列替换次数均为 0，首帧 CUDA 与 OpenCV 输出像素一致。此处没有实际摄像头输入。

此前两轮 120 秒原尺寸录像回放中，FP16 三路各自平均 18.56–19.51 FPS。并行运行其他视觉任务，无法保证每路持续 20 FPS。新增 48 帧中，2–6 m 段相对原 FP32 的中位误差分别为 FP16 1.15%、12 层 INT8 10.66%、两层 INT8 1.43%。两层 INT8 未显示稳定的加速收益。
