# Licensing and attribution

## Original code

The original source code in this repository is licensed under the [Apache License, Version 2.0](LICENSE) (SPDX `Apache-2.0`). This grant covers the project's own code on both branches. Third-party software, model artifacts and public data retain their respective terms.

## Depth Pro 2

This independent project builds on [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) by Peiyun Hu and colleagues. See the [upstream citation](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/CITATION.cff), [software license](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE), [model license](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL) and [third-party acknowledgements](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/ACKNOWLEDGEMENTS).

The Apple model license limits the model and its derivatives to non-commercial research and excludes product development. Obtain checkpoints and platform SDKs from their respective providers. No model weights, model binaries, third-party SDKs or calibration images are included. This project is unaffiliated with Apple, D-Robotics and NVIDIA.

## RGB-D example

[Desk comparison](docs/figures/desk.png) and [evaluation](docs/benchmark.md) use the [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), sequence `freiburg1_desk`, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit to Jürgen Sturm, Nikolas Engelhard, Felix Endres, Wolfram Burgard and Daniel Cremers, *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012.

The RGB and registered depth frames were cropped and resized. The figure combines RGB timestamp `1305031468.195985` and depth timestamp `1305031468.188327` with our model outputs, labels and color mapping. The [public calibration example](docs/guide.md#public-calibration) uses the separate TUM sequence `freiburg3_cabinet` under the same data license. Both original sequences are available from TUM.
