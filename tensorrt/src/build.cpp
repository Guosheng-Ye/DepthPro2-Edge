#include "logger.hpp"
#include <NvOnnxParser.h>

#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

using namespace nvinfer1;

int main(int argc, char** argv) try {
  if (argc != 3) {
    std::cerr << "Usage: dp2_build model.onnx model.engine\n";
    return 2;
  }
  Logger logger;
  auto start = std::chrono::steady_clock::now();
  std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
  if (!builder) throw std::runtime_error("TensorRT builder unavailable");
  std::unique_ptr<INetworkDefinition> net(builder->createNetworkV2(0));
  std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
  if (!net || !config) throw std::runtime_error("Cannot allocate builder objects");
  std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*net, logger));
  if (!parser || !parser->parseFromFile(argv[1], int(ILogger::Severity::kWARNING)))
    throw std::runtime_error("ONNX parsing failed");

  // Q/DQ scales come from the ONNX graph. The remaining layers may use FP16.
  config->setFlag(BuilderFlag::kFP16);
  config->setFlag(BuilderFlag::kOBEY_PRECISION_CONSTRAINTS);
  config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 384ULL << 20);
  config->setBuilderOptimizationLevel(2);
  config->setProfilingVerbosity(ProfilingVerbosity::kDETAILED);
  int protectedLayers = 0, quantizers = 0;
  for (int i = 0; i < net->getNbLayers(); ++i) {
    auto* layer = net->getLayer(i);
    std::string name = layer->getName();
    if (layer->getType() == LayerType::kQUANTIZE) ++quantizers;
    // DP2-S block zero has attention scores outside the FP16 range.
    if (name == "/blocks.0/attn/MatMul" || name == "/blocks.0/attn/Softmax") {
      layer->setPrecision(DataType::kFLOAT);
      layer->setOutputType(0, DataType::kFLOAT);
      std::cout << "FP32 " << name << '\n';
      ++protectedLayers;
    }
  }
  if (protectedLayers != 2) throw std::runtime_error("Missing DP2-S block-0 MatMul or Softmax. Check the exported node names.");
  std::cout << "Layers=" << net->getNbLayers() << " quantizers=" << quantizers << std::endl;
  std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*net, *config));
  if (!plan) throw std::runtime_error("TensorRT engine build failed");
  std::ofstream out(argv[2], std::ios::binary);
  out.write(static_cast<const char*>(plan->data()), plan->size());
  out.close();
  if (!out) throw std::runtime_error("Failed to write engine");
  std::cout << "Saved " << argv[2] << " bytes=" << plan->size() << " seconds="
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << '\n';
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
