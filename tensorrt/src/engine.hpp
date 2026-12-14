#pragma once
#include "logger.hpp"
#include <cuda_runtime_api.h>
#include <memory>
#include <string>
#include <vector>

class Engine {
 public:
  static constexpr const char* timingKey = "gpu";
  explicit Engine(const std::string& path);
  ~Engine();
  int width() const { return width_; }
  int height() const { return height_; }
  float infer(const std::vector<float>& image, std::vector<float>& inverse);
  void inspect(const std::string& path) const;

 private:
  Logger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  int width_, height_;
  cudaStream_t stream_{};
  cudaEvent_t start_{}, stop_{};
  void* input_{};
  void* output_{};
  void release();
};
