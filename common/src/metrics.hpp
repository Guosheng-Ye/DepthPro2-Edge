#pragma once
#include "mono_depth/mono_depth.hpp"
#include <array>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>

struct Timing {
  std::vector<float> ms;

  void write(cv::FileStorage& out, const char* key) {
    const double mean = std::accumulate(ms.begin(), ms.end(), 0.) / ms.size();
    out << key << "{" << "mean_ms" << mean << "p50_ms" << mono_depth::percentile(ms, 50)
        << "p95_ms" << mono_depth::percentile(ms, 95) << "}";
  }
};

struct Evaluation {
  struct Band {
    double lo, hi;
    std::vector<float> medians, p90s, ratios;
    Band(double a, double b) : lo(a), hi(b) {}
  };
  std::array<Band, 3> bands{Band(.3, 2), Band(2, 6), Band(6, 20)};
  int invalid = 0;
  int valid = 0;

  void add(const std::string& file, const std::vector<float>& pred, double fxOverWidth) {
    std::vector<float> ref(pred.size());
    std::ifstream f(file, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(ref.data()), ref.size() * sizeof(float)) || f.peek() != EOF)
      throw std::runtime_error("Expected one FP32 inverse depth plane in " + file);
    for (auto& band : bands) {
      std::vector<float> ratios, errors;
      for (size_t i = 0; i < ref.size(); ++i) {
        if (!(ref[i] > 0)) continue;
        const double d = fxOverWidth / ref[i];
        if (!(d > band.lo && d < band.hi)) continue;
        ++valid;
        if (pred[i] <= 0) ++invalid;
        const float ratio = ref[i] / std::max(pred[i], 1e-9f);
        ratios.push_back(ratio);
        errors.push_back(std::abs(ratio - 1));
      }
      if (errors.size() < 100) continue;
      band.medians.push_back(mono_depth::percentile(errors, 50));
      band.p90s.push_back(mono_depth::percentile(errors, 90));
      band.ratios.push_back(mono_depth::percentile(ratios, 50));
    }
  }

  void write(cv::FileStorage& out) {
    out << "reference_pixels" << valid << "nonpositive_in_range" << invalid << "bands" << "[";
    for (auto& band : bands) {
      out << "{" << "lo_m" << band.lo << "hi_m" << band.hi << "frames" << int(band.medians.size());
      if (!band.medians.empty()) {
        out << "median_rel" << mono_depth::percentile(band.medians, 50)
            << "p90_rel" << mono_depth::percentile(band.p90s, 50)
            << "ratio" << mono_depth::percentile(band.ratios, 50);
      }
      out << "}";
    }
    out << "]";
  }
};
