#include "engine.hpp"
#include <fstream>
#include <stdexcept>

namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}

Engine::Engine(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  auto size = file.tellg();
  if (size <= 0) throw std::runtime_error("Missing or empty engine: " + path);
  std::vector<char> bytes(static_cast<size_t>(size));
  if (!file.seekg(0).read(bytes.data(), size)) throw std::runtime_error("Engine read failed");
  runtime_.reset(nvinfer1::createInferRuntime(logger_));
  if (!runtime_) throw std::runtime_error("TensorRT runtime unavailable");
  engine_.reset(runtime_->deserializeCudaEngine(bytes.data(), bytes.size()));
  if (!engine_) throw std::runtime_error("Cannot deserialize engine on this device");
  const auto in = engine_->getTensorShape("image");
  const auto out = engine_->getTensorShape("inverse_depth");
  using namespace nvinfer1;
  if (engine_->getNbIOTensors() != 2 || in.nbDims != 4 || out.nbDims != 4 ||
      in.d[0] != 1 || in.d[1] != 3 || in.d[2] <= 0 || in.d[3] <= 0 ||
      out.d[0] != 1 || out.d[1] != 1 || out.d[2] != in.d[2] || out.d[3] != in.d[3] ||
      engine_->getTensorIOMode("image") != TensorIOMode::kINPUT ||
      engine_->getTensorIOMode("inverse_depth") != TensorIOMode::kOUTPUT ||
      engine_->getTensorDataType("image") != DataType::kFLOAT ||
      engine_->getTensorDataType("inverse_depth") != DataType::kFLOAT ||
      engine_->getTensorFormat("image") != TensorFormat::kLINEAR ||
      engine_->getTensorFormat("inverse_depth") != TensorFormat::kLINEAR)
    throw std::runtime_error("Expected static FP32 image[1,3,H,W] and inverse_depth[1,1,H,W]");
  height_ = in.d[2];
  width_ = in.d[3];
  context_.reset(engine_->createExecutionContext());
  if (!context_) throw std::runtime_error("Cannot create TensorRT execution context");
  const auto plane = sizeof(float) * width_ * height_;
  try {
    check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    check(cudaEventCreate(&start_));
    check(cudaEventCreate(&stop_));
    check(cudaMalloc(&input_, 3 * plane));
    check(cudaMalloc(&output_, plane));
    if (!context_->setTensorAddress("image", input_) ||
        !context_->setTensorAddress("inverse_depth", output_))
      throw std::runtime_error("TensorRT I/O binding failed");
  } catch (...) {
    release();
    throw;
  }
}

void Engine::release() {
  if (stream_) cudaStreamSynchronize(stream_);
  context_.reset();
  if (input_) cudaFree(input_);
  if (output_) cudaFree(output_);
  if (start_) cudaEventDestroy(start_);
  if (stop_) cudaEventDestroy(stop_);
  if (stream_) cudaStreamDestroy(stream_);
}

Engine::~Engine() { release(); }

float Engine::infer(const std::vector<float>& image, std::vector<float>& inverse) {
  const size_t pixels = size_t(width_) * height_;
  if (image.size() != pixels * 3) throw std::invalid_argument("Incorrect tensor size");
  inverse.resize(pixels);
  check(cudaMemcpyAsync(input_, image.data(), 3 * pixels * sizeof(float), cudaMemcpyHostToDevice, stream_));
  check(cudaEventRecord(start_, stream_));
  if (!context_->enqueueV3(stream_)) throw std::runtime_error("enqueueV3 failed");
  check(cudaEventRecord(stop_, stream_));
  check(cudaMemcpyAsync(inverse.data(), output_, pixels * sizeof(float), cudaMemcpyDeviceToHost, stream_));
  check(cudaStreamSynchronize(stream_));
  float ms;
  check(cudaEventElapsedTime(&ms, start_, stop_));
  return ms;
}

void Engine::inspect(const std::string& path) const {
  std::unique_ptr<nvinfer1::IEngineInspector> inspector(engine_->createEngineInspector());
  if (!inspector) throw std::runtime_error("Engine inspection unavailable");
  std::ofstream file(path);
  file << inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
  if (!file) throw std::runtime_error("Cannot write layer information");
}
