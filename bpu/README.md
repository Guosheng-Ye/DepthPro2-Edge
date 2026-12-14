# RDK S100P · BPU INT16

维护范围包括 DP2-S 的逐 token LayerNorm 改写、OpenExplorer 配置、HBM 推理和板端自测。目标架构为 `nash-m`。只需本目录与同级 `common/`。从解压后的顶层目录执行命令。

## 1. 导出 ONNX 和校准数据

先完成[开发机准备](../common/README.md)，设置 `DP2_SRC`、`DP2_CKPT`，生成 `out/cal320/`。

```bash
python bpu/export.py --upstream "$DP2_SRC" --checkpoint "$DP2_CKPT" \
  --calib out/cal320 --out out/bpu320
```

[导出脚本](export.py)会替换 12 个编码器块内的 24 个 LayerNorm。每个 token 先取 `m = max(max(abs(x)), 1e-6)`，再对 `x/m` 做中心化，将方差项中的 epsilon 改为 `epsilon/m²`。缩放限制了前缀 token 的平方幅值，减少 INT16 量化时图像 token 的精度损失。脚本打印首帧改写前后最大绝对差与原始输出绝对峰值之比。

导出目录包含浮点 `depthpro2-s_320x512.onnx`、`calib/*.npy` 和 `config.yaml`。INT16 量化在下一步完成。[编译模板](config.yaml.in)指定 float32 NCHW featuremap、外部归一化、INT16、float32 输出、latency、O2、4 个编译任务。不同分辨率请各用独立目录，避免混入旧校准帧。

## 2. 在开发机编译 HBM

以下示例使用已安装的 OpenExplorer 3.7.0 CPU 镜像。调整内存限额前先确认宿主机可用内存。320×512 的历史编译峰值约 15 GB。

```bash
bash bpu/compile.sh out/bpu320
```

默认使用 OE 3.7.0 的 S100/S600 CPU 镜像，可通过环境变量 `OE_IMAGE` 指定本地镜像名。[编译脚本](compile.sh)仅挂载本次导出目录，并限制容器内存和交换空间总量为 20 GiB。

将生成的 `out/bpu320/bpu_model_output/depthpro2-s_320x512_int16_nashm.hbm` 放到板端的 `models/`。用其他分辨率时相应替换文件名。编译时应查看算子放置和 CPU 回退情况。历史上直接对原图做 INT16 曾出现余弦相似度高但深度尺度严重偏移，需按深度分段复核。

## 3. 在 S100P 构建并自测

系统需要 Hobot DNN/UCP 开发头文件、`libdnn`、`libhbucp` 和[共用依赖](../common/README.md)。推理使用 C++，自测脚本只用 Python 3 标准库生成一帧临时 BMP。

```bash
cmake -S bpu -B build-bpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-bpu -j1
RUN=build-bpu/dp2_run
MODEL=models/depthpro2-s_320x512_int16_nashm.hbm
bash bpu/smoke.sh "$RUN" "$MODEL"
```

[自测脚本](smoke.sh)会加载已有 HBM，检查毫米深度图和伪彩色图能否写出，随后删除合成数据。按[共用评测方法](../common/README.md)用独立样本运行 `--eval` 和 `--bench`。板端只需运行推理时，可省略自测脚本。

## 4. 相机、流媒体与录像

使用同一个 `dp2_run` 加载 HBM，可从 V4L2、RTSP、GStreamer、图片或本地录像读取 RGB 画面。用 `--out` 保存深度图、`--video-out` 录制伪彩视频、`--stream-out` 实时推流。[命令与标定文件示例](../common/README.md#相机与流媒体)

## 验证记录

新增媒体接口的主机测试使用固定输出规则替代硬件推理，覆盖视频编解码、裁剪、标定和输出。S100P 上的历史测试对应下列版本，新增接口仍待板端复测。

2026-12-14 整理后导出的 320×512 ONNX 和配置与原实测版本逐字节一致。RDK S100P 实机从新源码独立编译通过，复用已有 INT16 HBM 完成单帧自测，成功写出两类 PNG。该次未重新编译 HBM。开发机上的 OE x86 运行时仿真曾超时，以上运行结果来自实机。

历史 320×512 测试采用 71 帧多场景校准和 45 帧留出集，0.3–2、2–6、6–20 m 各段对原 FP32 的相对误差中位数分别为 1.4%、1.4%、4.6%。单线程设备推理约 11.9 ms。具体数值受图像分布、工具链和运行负载影响。
