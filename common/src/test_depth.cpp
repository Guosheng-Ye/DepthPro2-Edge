// Check the conversion and scoring convention without a model, camera or vendor SDK.
#include "metrics.hpp"
#include <cstdio>
#include <iostream>

int main() {
  std::vector<float> inv(32 * 32, 0.125f);
  auto depth = mono_depth::inverseToDepth(inv.data(), 32, 32, 16.0);
  if (depth.at<float>(0, 0) != 4.0f) return 1;
  std::vector<float> reference(inv.size(), 0.25f);
  const std::string file = "test_inverse.ref";
  {
    std::ofstream stream(file, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(reference.data()), reference.size() * sizeof(float));
  }
  // For fx / width = 1, the FP32 reference is 4 m. The prediction is twice as far.
  inv[0] = 0;
  Evaluation evaluation;
  evaluation.add(file, inv, 1);
  std::remove(file.c_str());
  if (evaluation.valid != 1024 || evaluation.invalid != 1 ||
      evaluation.bands[1].medians != std::vector<float>{1.0f} ||
      evaluation.bands[1].ratios != std::vector<float>{2.0f} ||
      !evaluation.bands[0].medians.empty() || !evaluation.bands[2].medians.empty()) return 1;
  std::cout << "Depth conversion and relative-error bands passed\n";
}
