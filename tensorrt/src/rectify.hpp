#pragma once
#include <opencv2/core.hpp>
#include <memory>

// Matches full-resolution OpenCV fixed-point remap, then INTER_AREA downsampling.
class Rectifier {
 public:
  Rectifier(const cv::Mat& map, const cv::Mat& fractions, cv::Size output);
  const cv::Mat& apply(const cv::Mat& bgr);

 private:
  struct Free { void operator()(void* ptr) const; };
  using Memory = std::unique_ptr<void, Free>;
  static Memory allocate(size_t bytes);
  cv::Size size_;
  cv::Mat small_;
  Memory map_, fractions_, pixels_, out_;
};
