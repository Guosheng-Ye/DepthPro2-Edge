#include "mono_depth/mono_depth.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <unordered_set>

namespace mono_depth {
namespace {

constexpr double kPi = 3.14159265358979323846;
const cv::Vec3f kMean{0.485F * 255.F, 0.456F * 255.F, 0.406F * 255.F};  // RGB
const cv::Vec3f kStd{0.229F * 255.F, 0.224F * 255.F, 0.225F * 255.F};

cv::Matx33d matrix3(const YAML::Node& node, const std::string& key) {
  if (!node || !node.IsSequence() || node.size() < 3) throw std::invalid_argument(key + " must be a 3x3 (or 3x4) matrix");
  cv::Matx33d m;
  for (int r = 0; r < 3; ++r) {
    if (!node[r].IsSequence() || node[r].size() < 3) throw std::invalid_argument(key + " must be a 3x3 (or 3x4) matrix");
    for (int c = 0; c < 3; ++c) m(r, c) = node[r][c].as<double>();
  }
  return m;
}

YAML::Node either(const YAML::Node& node, const char* a, const char* b) { return node[a] ? node[a] : node[b]; }

struct Points {
  std::vector<cv::Vec3d> p;
  std::vector<cv::Point2f> px;  // 对应像素（障碍框用）
};

Points backproject(const cv::Mat& depth, const cv::Matx33d& K, int stride, double v_min_frac, double z_max,
                   bool keep_px) {
  Points out;
  const int v0 = static_cast<int>(depth.rows * v_min_frac);
  const double fx = K(0, 0), fy = K(1, 1), cx = K(0, 2), cy = K(1, 2);
  for (int v = v0; v < depth.rows; v += stride) {
    const float* row = depth.ptr<float>(v);
    for (int u = 0; u < depth.cols; u += stride) {
      const double z = row[u];
      if (!std::isfinite(z) || z <= 0.1 || z >= z_max) continue;
      out.p.emplace_back((u - cx) / fx * z, (v - cy) / fy * z, z);
      if (keep_px) out.px.emplace_back(static_cast<float>(u), static_cast<float>(v));
    }
  }
  return out;
}

double median(std::vector<double> v) {
  const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
  std::nth_element(v.begin(), mid, v.end());
  if (v.size() % 2) return *mid;
  const double hi = *mid;
  return 0.5 * (hi + *std::max_element(v.begin(), mid));
}

std::optional<Plane> fitPlane(const std::vector<cv::Vec3d>& pts, const cv::Vec3d& up, const Params& p,
                              std::mt19937& rng) {
  if (pts.size() < 200) return std::nullopt;
  std::vector<double> dist(pts.size());
  for (std::size_t i = 0; i < pts.size(); ++i) dist[i] = cv::norm(pts[i]);
  const double thresh = p.ransac_thresh_frac * median(dist);
  // 打分用的降采样点（不放回）
  std::vector<std::size_t> idx(pts.size());
  for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  const std::size_t m = std::min<std::size_t>(static_cast<std::size_t>(p.ransac_score_points), pts.size());
  for (std::size_t i = 0; i < m; ++i) {
    std::uniform_int_distribution<std::size_t> pick(i, idx.size() - 1);
    std::swap(idx[i], idx[pick(rng)]);
  }
  std::vector<cv::Vec3d> sub(m);
  for (std::size_t i = 0; i < m; ++i) sub[i] = pts[idx[i]];
  const double cos_tilt = std::cos(p.max_tilt_deg * kPi / 180.0);
  std::uniform_int_distribution<std::size_t> any(0, m - 1);
  int best_score = -1;
  cv::Vec3d best_n;
  double best_d = 0;
  for (int it = 0; it < p.ransac_iters; ++it) {
    const cv::Vec3d a = sub[any(rng)], b = sub[any(rng)], c = sub[any(rng)];
    cv::Vec3d n = (b - a).cross(c - a);
    const double nn = cv::norm(n);
    if (nn <= 1e-12) continue;
    n /= nn;
    if (n.dot(up) < 0) n = -n;
    if (n.dot(up) < cos_tilt) continue;
    const double d = -n.dot(a);
    int score = 0;
    for (const auto& q : sub) score += std::abs(n.dot(q) + d) < thresh;
    if (score > best_score) best_score = score, best_n = n, best_d = d;
  }
  if (best_score < p.ransac_min_inlier * static_cast<double>(m)) return std::nullopt;
  // 全部点里的内点做 SVD 精修（协方差最小特征向量）
  cv::Vec3d c(0, 0, 0);
  std::vector<cv::Vec3d> inl;
  for (const auto& q : pts)
    if (std::abs(best_n.dot(q) + best_d) < thresh) inl.push_back(q), c += q;
  if (inl.size() < 3) return std::nullopt;
  c /= static_cast<double>(inl.size());
  cv::Matx33d cov = cv::Matx33d::zeros();
  for (const auto& q : inl) {
    const cv::Vec3d r = q - c;
    cov += r * r.t();
  }
  cv::Mat evals, evecs;
  cv::eigen(cv::Mat(cov), evals, evecs);  // 降序
  cv::Vec3d n(evecs.at<double>(2, 0), evecs.at<double>(2, 1), evecs.at<double>(2, 2));
  if (n.dot(up) < 0) n = -n;
  if (n.dot(up) < cos_tilt) return std::nullopt;
  Plane plane{n, -n.dot(c), 0.0};
  std::size_t count = 0;
  for (const auto& q : pts) count += std::abs(n.dot(q) + plane.d) < thresh;
  plane.inlier = static_cast<double>(count) / static_cast<double>(pts.size());
  return plane;
}

}  // namespace

// ---------------------------------------------------------------------------- 配置
CameraModel CameraModel::fromYaml(const YAML::Node& node) {
  CameraModel cam;
  const auto size = node["image_size"];
  if (!size || !size.IsSequence() || size.size() != 2) throw std::invalid_argument("camera.image_size must be [width, height]");
  cam.image_size = cv::Size(size[0].as<int>(), size[1].as<int>());
  cam.K = matrix3(either(node, "K", "K1"), "camera.K");
  auto d = either(node, "D", "D1");
  if (!d) d = node["dist"];
  if (d) {
    const YAML::Node flat = d.IsSequence() && d.size() > 0 && d[0].IsSequence() ? d[0] : d;  // [[...]] 或 [...]
    for (const auto& v : flat) cam.dist.push_back(v.as<double>());
  }
  const auto r = either(node, "R", "R1");
  if (r) cam.R = matrix3(r, "camera.R");
  const auto pm = either(node, "P", "P1");
  cam.P = pm ? matrix3(pm, "camera.P") : cam.K;
  if (cam.image_size.width <= 0 || cam.image_size.height <= 0 || cam.K(0, 0) <= 0 || cam.P(0, 0) <= 0)
    throw std::invalid_argument("camera intrinsics are invalid");
  return cam;
}

Params Params::fromYaml(const YAML::Node& node) { return fromYaml(node, Params{}); }

Params Params::fromYaml(const YAML::Node& node, Params p) {
  if (!node) return p;
  if (!node.IsMap()) throw std::invalid_argument("mono_depth params must be a map");
  static const std::unordered_set<std::string> known{
      "input_width", "input_height", "camera_height_m", "camera_pitch_deg", "scale_correction", "ground_region",
      "max_tilt_deg", "scale_min", "scale_max", "scale_window", "scale_ema", "hold_s", "default_scale",
      "ground_stride", "ground_max_range_m", "min_ground_points", "ransac_iters", "ransac_score_points",
      "ransac_thresh_frac", "ransac_min_inlier", "ransac_seed", "corridor_width_m", "side_width_m",
      "obstacle_min_height_m", "obstacle_max_height_m", "obstacle_max_range_m", "obstacle_stride",
      "min_obstacle_points", "nearest_percentile"};
  for (const auto& e : node)
    if (!known.count(e.first.as<std::string>())) throw std::invalid_argument("unknown mono_depth parameter: " + e.first.as<std::string>());
#define MD_READ(name) if (node[#name]) p.name = node[#name].as<decltype(p.name)>()
  MD_READ(input_width); MD_READ(input_height); MD_READ(camera_height_m); MD_READ(camera_pitch_deg);
  MD_READ(scale_correction); MD_READ(ground_region); MD_READ(max_tilt_deg); MD_READ(scale_min); MD_READ(scale_max);
  MD_READ(scale_window); MD_READ(scale_ema); MD_READ(hold_s); MD_READ(default_scale); MD_READ(ground_stride);
  MD_READ(ground_max_range_m); MD_READ(min_ground_points); MD_READ(ransac_iters); MD_READ(ransac_score_points);
  MD_READ(ransac_thresh_frac); MD_READ(ransac_min_inlier); MD_READ(ransac_seed); MD_READ(corridor_width_m);
  MD_READ(side_width_m); MD_READ(obstacle_min_height_m); MD_READ(obstacle_max_height_m); MD_READ(obstacle_max_range_m);
  MD_READ(obstacle_stride); MD_READ(min_obstacle_points); MD_READ(nearest_percentile);
#undef MD_READ
  p.validate();
  return p;
}

void Params::validate() const {
  auto need = [](bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("mono_depth parameter out of range: ") + what);
  };
  need(input_width > 0 && input_width % 32 == 0 && input_height > 0 && input_height % 32 == 0, "input size (multiple of 32)");
  if (scale_correction) need(camera_height_m > 0.05 && camera_height_m < 5.0, "camera_height_m");
  need(std::abs(camera_pitch_deg) < 60.0, "camera_pitch_deg");
  need(ground_region > 0 && ground_region <= 1, "ground_region");
  need(max_tilt_deg > 0 && max_tilt_deg < 89, "max_tilt_deg");
  need(scale_min > 0 && scale_min < 1 && scale_max > 1, "scale_min/scale_max");
  need(scale_window >= 1 && scale_ema > 0 && scale_ema <= 1 && hold_s >= 0 && default_scale > 0, "scale smoothing");
  need(ground_stride >= 1 && obstacle_stride >= 1 && ransac_iters >= 1 && ransac_score_points >= 3, "strides/ransac");
  need(ransac_thresh_frac > 0 && ransac_min_inlier > 0 && ransac_min_inlier < 1, "ransac thresholds");
  need(corridor_width_m > 0 && side_width_m >= 0, "corridor/side width");
  need(obstacle_min_height_m >= 0 && obstacle_max_height_m > obstacle_min_height_m, "obstacle heights");
  need(obstacle_max_range_m > 0 && min_obstacle_points >= 1 && nearest_percentile >= 0 && nearest_percentile <= 100,
       "obstacle range/points/percentile");
}

// ---------------------------------------------------------------------------- 前处理
Preprocessor::Preprocessor(const CameraModel& camera, cv::Size input_size, bool center_crop)
    : camera_(camera), input_size_(input_size), roi_(cv::Point(), camera.image_size) {
  if (center_crop) {
    const double aspect = double(input_size.width) / input_size.height;
    roi_.width = std::min(camera.image_size.width, cvRound(camera.image_size.height * aspect));
    roi_.height = std::min(camera.image_size.height, cvRound(camera.image_size.width / aspect));
    roi_.x = (camera.image_size.width - roi_.width) / 2;
    roi_.y = (camera.image_size.height - roi_.height) / 2;
  }
  const double sx = double(input_size.width) / roi_.width;
  const double sy = double(input_size.height) / roi_.height;
  if (!center_crop && std::abs(sx - sy) > 1e-3)
    throw std::invalid_argument("Source and model aspect ratios differ. Use a matching model or --crop");
  cv::initUndistortRectifyMap(cv::Mat(camera.K), cv::Mat(camera.dist), cv::Mat(camera.R), cv::Mat(camera.P),
                              camera.image_size, CV_16SC2, map1_, map2_);
  K_input_ = camera.P;
  K_input_(0, 2) -= roi_.x;
  K_input_(1, 2) -= roi_.y;
  for (int c = 0; c < 3; ++c) K_input_(0, c) *= sx, K_input_(1, c) *= sy;
}

cv::Mat Preprocessor::resizeRectified(const cv::Mat& bgr) const {
  if (roi_.size() == input_size_) return bgr(roi_);
  cv::Mat small;
  cv::resize(bgr(roi_), small, input_size_, 0, 0, cv::INTER_AREA);
  return small;
}

cv::Mat Preprocessor::rectify(const cv::Mat& bgr) const {
  if (bgr.size() != camera_.image_size || bgr.type() != CV_8UC3)
    throw std::invalid_argument("frame " + std::to_string(bgr.cols) + "x" + std::to_string(bgr.rows) +
                                " does not match calibration " + std::to_string(camera_.image_size.width) + "x" +
                                std::to_string(camera_.image_size.height));
  cv::Mat full;
  cv::remap(bgr, full, map1_, map2_, cv::INTER_LINEAR);
  return resizeRectified(full);
}

void Preprocessor::toTensor(const cv::Mat& rect, std::vector<float>& tensor) const {
  const int h = rect.rows, w = rect.cols;
  tensor.resize(static_cast<std::size_t>(3) * h * w);
  float* r = tensor.data();
  float* g = r + static_cast<std::size_t>(h) * w;
  float* b = g + static_cast<std::size_t>(h) * w;
  const float sr = 1.F / kStd[0], sg = 1.F / kStd[1], sb = 1.F / kStd[2];
  for (int y = 0; y < h; ++y) {
    const auto* px = rect.ptr<cv::Vec3b>(y);
    for (int x = 0; x < w; ++x, ++r, ++g, ++b) {
      *r = (px[x][2] - kMean[0]) * sr;
      *g = (px[x][1] - kMean[1]) * sg;
      *b = (px[x][0] - kMean[2]) * sb;
    }
  }
}

std::vector<cv::Point2f> Preprocessor::toOriginalPixels(const std::vector<cv::Point2f>& in) const {
  if (in.empty()) return {};
  const cv::Matx33d Kinv = K_input_.inv();
  std::vector<cv::Point3d> rays;
  for (const auto& q : in) {
    cv::Vec3d ray = camera_.R.t() * (Kinv * cv::Vec3d(q.x, q.y, 1.0));  // 校正系 → 原始相机系
    rays.emplace_back(ray[0] / ray[2], ray[1] / ray[2], 1.0);
  }
  std::vector<cv::Point2d> out;
  cv::projectPoints(rays, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), cv::Mat(camera_.K), cv::Mat(camera_.dist), out);
  return {out.begin(), out.end()};
}

// ---------------------------------------------------------------------------- 后处理
cv::Mat inverseToDepth(const float* inverse, int width, int height, double fx) {
  cv::Mat depth(height, width, CV_32F);
  const float k = static_cast<float>(fx / width);
  for (int i = 0; i < width * height; ++i) depth.ptr<float>()[i] = k / std::max(inverse[i], 1e-6F);
  return depth;
}

cv::Vec3d upVector(double pitch_deg) {
  const double p = pitch_deg * kPi / 180.0;
  return {0.0, -std::cos(p), -std::sin(p)};
}

std::optional<Plane> fitGround(const cv::Mat& depth, const cv::Matx33d& K, const cv::Vec3d& up, const Params& p,
                               std::mt19937& rng) {
  const auto pts = backproject(depth, K, p.ground_stride, 1.0 - p.ground_region, p.ground_max_range_m, false);
  if (static_cast<int>(pts.p.size()) < p.min_ground_points) return std::nullopt;
  return fitPlane(pts.p, up, p, rng);
}

ScaleTracker::ScaleTracker(const Params& params) : p_(params), up_(upVector(params.camera_pitch_deg)), rng_(params.ransac_seed) {}

void ScaleTracker::reset() {
  hist_.clear();
  log_s_.reset();
  t_ok_ = 0;
  rng_.seed(p_.ransac_seed);
}

ScaleResult ScaleTracker::update(const cv::Mat& depth, const cv::Matx33d& K, double t) {
  ScaleResult r;
  if (const auto g = fitGround(depth, K, up_, p_, rng_)) {
    r.h_est = g->d;
    r.tilt_deg = std::acos(std::min(1.0, g->n.dot(up_))) * 180.0 / kPi;
    r.inlier = g->inlier;
    if (g->d > 1e-6) {
      const double s = p_.camera_height_m / g->d;
      r.raw_scale = s;
      if (s >= p_.scale_min && s <= p_.scale_max) {
        r.ground = true;
        r.plane = g;
        hist_.push_back(std::log(s));
        while (static_cast<int>(hist_.size()) > p_.scale_window) hist_.pop_front();
        const double med = median({hist_.begin(), hist_.end()});
        log_s_ = log_s_ ? (1 - p_.scale_ema) * *log_s_ + p_.scale_ema * med : med;
        t_ok_ = t;
      }
    }
  }
  if (!log_s_) {
    r.scale = p_.default_scale;
    r.state = "default";
    return r;
  }
  r.scale = std::exp(*log_s_);
  r.state = r.ground ? "ok" : (t - t_ok_ <= p_.hold_s ? "hold" : "stale");
  return r;
}

float percentile(std::vector<float>& v, double q) {
  v.erase(std::remove_if(v.begin(), v.end(), [](float x) { return !std::isfinite(x); }), v.end());
  if (v.empty()) return kNoObstacle;
  const double pos = q / 100.0 * static_cast<double>(v.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(lo), v.end());
  const float a = v[lo];
  if (lo + 1 >= v.size()) return a;
  const float b = *std::min_element(v.begin() + static_cast<std::ptrdiff_t>(lo) + 1, v.end());
  return static_cast<float>(a + (pos - static_cast<double>(lo)) * (b - a));
}

Obstacles findObstacles(const cv::Mat& depth, const cv::Matx33d& K, const std::optional<Plane>& plane, const Params& p) {
  Obstacles o;
  o.plane_used = plane.has_value();
  const auto pts = backproject(depth, K, p.obstacle_stride, 0.0, p.obstacle_max_range_m, true);
  const cv::Vec3d up = upVector(p.camera_pitch_deg);
  const double half = p.corridor_width_m / 2;
  std::array<std::vector<float>, 3> z;
  std::array<cv::Rect2f, 3> box;
  for (std::size_t i = 0; i < pts.p.size(); ++i) {
    const auto& q = pts.p[i];
    const double h = plane ? plane->n.dot(q) + plane->d : p.camera_height_m + q.dot(up);
    if (h <= p.obstacle_min_height_m || h >= p.obstacle_max_height_m || std::abs(q[0]) >= half + p.side_width_m) continue;
    const int s = q[0] < -half ? 0 : (q[0] > half ? 2 : 1);
    z[s].push_back(static_cast<float>(q[2]));
    const cv::Rect2f px(pts.px[i].x, pts.px[i].y, static_cast<float>(p.obstacle_stride), static_cast<float>(p.obstacle_stride));
    box[s] = z[s].size() == 1 ? px : (box[s] | px);
  }
  for (int s = 0; s < 3; ++s) {
    o.count[s] = static_cast<int>(z[s].size());
    if (o.count[s] >= p.min_obstacle_points) {
      o.nearest[s] = percentile(z[s], p.nearest_percentile);
      o.box[s] = box[s];
    }
  }
  return o;
}

DepthResult postprocess(const std::vector<float>& inverse, const Params& p, const cv::Matx33d& K, ScaleTracker* tracker,
                        double t) {
  if (inverse.size() != static_cast<std::size_t>(p.input_width) * p.input_height)
    throw std::invalid_argument("inverse depth size does not match the model input");
  DepthResult r;
  r.K = K;
  r.depth = inverseToDepth(inverse.data(), p.input_width, p.input_height, K(0, 0));
  if (tracker && p.scale_correction) {
    r.scale = tracker->update(r.depth, K, t);
  } else {
    r.scale.scale = 1.0;
    r.scale.state = "off";
  }
  const double s = r.scale.scale;
  if (s != 1.0) r.depth *= s;
  std::optional<Plane> plane;
  if (r.scale.ground && r.scale.plane) plane = Plane{r.scale.plane->n, r.scale.plane->d * s, r.scale.plane->inlier};
  r.obstacles = findObstacles(r.depth, K, plane, p);
  std::vector<float> sample;
  sample.reserve(r.depth.total() / 16 + 1);
  for (int y = 0; y < r.depth.rows; y += 4)
    for (int x = 0; x < r.depth.cols; x += 4) sample.push_back(r.depth.at<float>(y, x));
  auto copy = sample;
  r.p5 = percentile(sample, 5);
  r.p95 = percentile(copy, 95);
  return r;
}

cv::Mat colorizeDepth(const cv::Mat& depth, double dmin, double dmax) {
  cv::Mat t(depth.size(), CV_8U);
  const double a = 1 / dmax, b = 1 / dmin - 1 / dmax;
  for (int y = 0; y < depth.rows; ++y) {
    const float* d = depth.ptr<float>(y);
    auto* o = t.ptr<std::uint8_t>(y);
    for (int x = 0; x < depth.cols; ++x) {
      const double z = std::isfinite(d[x]) ? std::clamp<double>(d[x], dmin, dmax) : dmax;
      o[x] = cv::saturate_cast<std::uint8_t>((1 / z - a) / b * 255.0);
    }
  }
  cv::Mat color;
  cv::applyColorMap(t, color, cv::COLORMAP_TURBO);
  return color;
}

}  // namespace mono_depth
