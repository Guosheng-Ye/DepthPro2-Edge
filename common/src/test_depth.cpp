// Check the conversion and scoring convention without a model, camera or vendor SDK.
#include "metrics.hpp"
#include <cstdio>
#include <iostream>

int main() {
  // Center crop 16:9 to 16:10. The focal length scales with the retained 1152 columns.
  mono_depth::CameraModel cam;
  cam.image_size = {1280,720};
  cam.P = cam.K = cv::Matx33d(720,0,640, 0,720,360, 0,0,1);
  mono_depth::Preprocessor cropped(cam, {512,320}, true);
  const auto& k = cropped.inputK();
  if (k(0,0) != 320 || k(1,1) != 320 || k(0,2) != 256 || k(1,2) != 160) return 1;
  const auto center = cropped.toOriginalPixels({{256,160}});
  if (center[0] != cv::Point2f(640,360)) return 1;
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
