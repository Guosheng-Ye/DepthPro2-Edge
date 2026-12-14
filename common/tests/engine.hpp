#pragma once
#include <string>
#include <vector>

// Host test only. Use the normalized red channel so different inputs produce different depths.
class Engine {
 public:
  explicit Engine(const std::string&) {}
  static constexpr const char* timingKey = "test";
  int width() const { return 64; }
  int height() const { return 32; }
  float infer(const std::vector<float>& input, std::vector<float>& inverse) const {
    inverse.resize(width() * height());
    for (size_t i = 0; i < inverse.size(); ++i) inverse[i] = input[i] > 0 ? 0.5f : 0.25f;
    return 0;
  }
};
