// S100P BPU 推理（hobot-dnn / UCP）：单输入单输出、float32 NCHW 的 HBM（Depth Pro 2-S 深度模型）。
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class Engine {
 public:
  explicit Engine(const std::string& hbm_path);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  static constexpr const char* timingKey = "bpu";
  int width() const { return static_cast<int>(in_dims_[3]); }
  int height() const { return static_cast<int>(in_dims_[2]); }
  float infer(const std::vector<float>& input, std::vector<float>& output);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::array<std::int64_t, 4> in_dims_{}, out_dims_{};
};
