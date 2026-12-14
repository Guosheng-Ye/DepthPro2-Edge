# RDK S100P · BPU INT16

维护范围包括 DP2-S 的逐 token LayerNorm 改写、OpenExplorer 配置、HBM 推理和板端自测。目标架构为 `nash-m`。只需本目录与同级 `common/`。从解压后的顶层目录执行命令。

## 1. 导出 ONNX 和校准数据

先完成[开发机准备](../common/README.md)，生成 `out/cal320/`。

```bash
python bpu/export.py --calib out/cal320 --out out/bpu320
```

[导出脚本](export.py)会替换 12 个编码器块内的 24 个 LayerNorm。每个 token 先取 `m = max(max(abs(x)), 1e-6)`，再对 `x/m` 做中心化，将方差项中的 epsilon 改为 `epsilon/m²`。缩放限制了前缀 token 的平方幅值，减少 INT16 量化时图像 token 的精度损失。脚本打印首帧改写前后最大绝对差与原始输出绝对峰值之比。

导出目录包含浮点 `depthpro2-s_320x512.onnx`、`calib/*.npy` 和 `config.yaml`。INT16 量化在下一步完成。[编译模板](config.yaml.in)指定 float32 NCHW featuremap、外部归一化、INT16、float32 输出、latency、O2、4 个编译任务。不同分辨率请各用独立目录，避免混入旧校准帧。

## 2. 在开发机编译 HBM

先通过 D-Robotics 开发者平台获取 S100/S600 的 OpenExplorer 3.7.0 CPU 镜像。默认镜像名为 `registry.d-robotics.cc/deliver/ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0`。调整内存限额前先确认宿主机可用内存。320×512 的历史编译峰值约 15 GB。

```bash
bash bpu/compile.sh out/bpu320
```

默认使用 OE 3.7.0 的 S100/S600 CPU 镜像，可通过环境变量 `OE_IMAGE` 指定本地镜像名。[编译脚本](compile.sh)仅挂载本次导出目录，并限制容器内存和交换空间总量为 20 GiB。

将生成的 `out/bpu320/bpu_model_output/depthpro2-s_320x512_int16_nashm.hbm` 放到板端的 `models/`。用其他分辨率时相应替换文件名。编译时应查看算子放置和 CPU 回退情况。历史上直接对原图做 INT16 曾出现余弦相似度高但深度尺度严重偏移，需按深度分段复核。

### 编译日志和等待时间

公开校准测试中，校准约 6 分 15 秒，HBM 编译约 65 分 40 秒，整个脚本约 73 分钟。收尾时观察到容器占用 14.2 GiB，建议预留 20 GiB 可用内存。远程长任务可以使用 tmux，另开终端检查 `out/bpu320/hb_compile.log`。

- OE 3.7.0 可能报告 featuremap 模式忽略 `input_layout_train`、`norm_type` 已弃用。预处理仍由模型外部完成。
- 如出现 Reshape 异常并紧跟 `Reset batch_size=1 and execute forward again...`，检查校准是否重新从 0/48 开始。若进程退出或没有继续处理，请查看最后一条错误。
- 进度达到 100% 后本次仍等待了约 5 分钟。等到 `The hb_compile completes running.` 再复制 HBM。确认输入输出分别是 FLOAT32 的 `[1,3,320,512]` 和 `[1,1,320,512]`。

### 开发机离线仿真

先完成[公开评测帧准备](../docs/benchmark.zh-CN.md)。使用同一镜像和已经编译的 320×512 HBM。

```bash
python common/prepare.py --images out/tum/data/rgb --out out/tum/sim-input
bash bpu/simulate.sh --first
```

首帧写入 `out/tum/hbm-preview/000000.bin`。去掉 `--first` 可以仿真全部帧，结果进入 `out/tum/pred/hbm/`。本次单帧耗时约 6 分钟，适合核对模型输出。实机延迟需要在 S100P 上测量。

## 3. 在 S100P 构建并自测

系统需要 Hobot DNN/UCP 开发头文件、`libdnn`、`libhbucp` 和[共用依赖](../common/README.md)。内置自测由 C++ 生成测试帧。默认加载 `models/depthpro2-s_320x512_int16_nashm.hbm`。

```bash
cmake -S bpu -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
./build/dp2_run --demo
```

生成的毫米图与伪彩图位于 `out/demo/`。使用自己的 HBM 和已校正图片时，指定文件路径，并把 `420` 换成实际焦距。

```bash
./build/dp2_run models/custom.hbm image.png --fx=420 --crop --out=out/pred
```

[原自测脚本](smoke.sh)仍兼容显式传入程序和 HBM 路径的调用。精度和测速见[共用说明](../common/README.md#板端运行)。

## 4. 相机、流媒体与录像

使用同一个 `dp2_run` 加载 HBM，可从 V4L2、RTSP、GStreamer、图片或本地录像读取 RGB 画面。用 `--out` 保存深度图、`--video-out` 录制伪彩视频、`--stream-out` 实时推流。[命令与标定文件示例](../common/README.md#相机与流媒体)

## 验证记录

公开校准的 INT16 HBM 在 OE 3.7.0 x86 上完成 48 帧仿真。AbsRel 为 0.15375，相对 FP32 的中位偏差为 2.056%。S100P 本轮离线。此前板端已用另一份模型验证加载、推理和 PNG 输出。新媒体路径和简短命令已通过主机测试，仍需 S100P 硬件复测。

历史 320×512 测试采用 71 帧多场景校准和 45 帧留出集，0.3–2、2–6、6–20 m 各段对原 FP32 的相对误差中位数分别为 1.4%、1.4%、4.6%。单线程设备推理约 11.9 ms。具体数值受图像分布、工具链和运行负载影响。
