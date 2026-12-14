// 单目米制深度（Depth Pro 2-S）算法核心库：前处理、逆深度 → 米、逐帧尺度校正、前方障碍距离。
//
// C++17。推理由调用方完成。每路视频使用独立的 ScaleTracker。
//
// 坐标系：校正后的相机光学系，X 右、Y 下、Z 前（米）；深度为沿光轴的 Z。
// 模型契约：输入 1x3xHxW float32（RGB、ImageNet 归一化、NCHW），输出 1x1xHxW 焦距归一化逆深度 inv，
// 深度 Z = fx / (W · inv)，fx 为模型输入分辨率下的焦距（像素）。
#pragma once

#include <yaml-cpp/yaml.h>

#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <opencv2/core.hpp>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace mono_depth {

constexpr float kNoObstacle = std::numeric_limits<float>::quiet_NaN();

// 相机标定：原始图分辨率下的内参与畸变，可选极线校正旋转 R 与校正后投影 P（双目标定的左目即如此）。
// 没有 R/P 时只去畸变（R = I，P = K）。
struct CameraModel {
  cv::Size image_size;
  cv::Matx33d K = cv::Matx33d::eye();
  std::vector<double> dist;  // OpenCV 顺序 k1 k2 p1 p2 [k3 ...]
  cv::Matx33d R = cv::Matx33d::eye();
  cv::Matx33d P = cv::Matx33d::eye();  // 3x3 部分；未给时等于 K

  // 支持两种键名：K/D/R/P（单目标定）或 K1/D1/R1/P1（双目标定的 stereo.json，左目）；image_size: [w, h]。
  static CameraModel fromYaml(const YAML::Node& node);
};

struct Params {
  // —— 模型输入（须与 HBM/ONNX 一致）——
  int input_width{512};
  int input_height{320};
  // —— 安装 ——
  double camera_height_m{0.0};    // 启用地面校正时提供实际光心离地高度
  double camera_pitch_deg{0.0};   // 光轴向下俯视为正
  // —— 尺度校正（地面平面 + 安装高度）——
  bool scale_correction{false};
  double ground_region{0.5};      // 只在图像下部这一比例的行里拟合地面
  double max_tilt_deg{25.0};      // 地面法向与先验“上方向”的最大夹角
  double scale_min{0.6};          // 单帧尺度合理范围：零样本尺度误差的实测范围；超出多半是把平台/台面当成地面
  double scale_max{1.6};
  int scale_window{9};            // 对数域滑动中位数窗口
  double scale_ema{0.3};          // 指数平滑系数
  double hold_s{3.0};             // 看不到地面时沿用上次尺度的时长，超过标记 stale
  double default_scale{1.0};      // 从未成功拟合时的尺度
  int ground_stride{4};
  double ground_max_range_m{15.0};
  int min_ground_points{400};
  int ransac_iters{128};
  int ransac_score_points{1500};
  double ransac_thresh_frac{0.03};  // 内点阈值 = 该比例 × 点到相机距离的中位数（尺度无关）
  double ransac_min_inlier{0.3};
  std::uint32_t ransac_seed{0};
  // —— 障碍 ——
  double corridor_width_m{0.8};   // 中间扇区宽度（机器人通行宽度）
  double side_width_m{1.5};       // 左右扇区各自的横向范围
  double obstacle_min_height_m{0.10};
  double obstacle_max_height_m{1.2};
  double obstacle_max_range_m{6.0};
  int obstacle_stride{3};
  int min_obstacle_points{15};
  double nearest_percentile{2.0};  // 最近距离取障碍点 Z 的该分位，抗离群点

  // 未知键、越界值抛 std::invalid_argument；defaults 为未给出的键的取值
  static Params fromYaml(const YAML::Node& node);
  static Params fromYaml(const YAML::Node& node, Params defaults);
  void validate() const;
};

// 前处理：原图（BGR，标定分辨率）→ 极线校正 + 去畸变到标定分辨率 → INTER_AREA 缩到模型输入 → RGB ImageNet 归一化 NCHW。
// 与量化校准数据的生成方式一致（common/prepare.py）。
class Preprocessor {
 public:
  Preprocessor(const CameraModel& camera, cv::Size input_size, bool center_crop = false);
  cv::Mat resizeRectified(const cv::Mat& bgr) const;  // 已校正图像，按相同的裁剪区域缩放
  cv::Mat rectify(const cv::Mat& bgr) const;                               // 返回模型输入尺寸的校正图（BGR）
  void toTensor(const cv::Mat& rectified_bgr, std::vector<float>& tensor) const;  // 1x3xHxW
  const cv::Matx33d& inputK() const { return K_input_; }                  // 模型输入分辨率下的校正后内参
  // 校正后模型图像素 → 原始图像素（用于把框换算回相机原始坐标）
  std::vector<cv::Point2f> toOriginalPixels(const std::vector<cv::Point2f>& rectified_input_px) const;
  const CameraModel& camera() const { return camera_; }

 private:
  CameraModel camera_;
  cv::Size input_size_;
  cv::Rect roi_;
  cv::Matx33d K_input_;
  cv::Mat map1_, map2_;
};

// 逆深度（模型输出，H×W）→ 深度（米，CV_32F）。inv ≤ 1e-6 处按 1e-6 处理（极远）。
cv::Mat inverseToDepth(const float* inverse, int width, int height, double fx);

struct Plane {
  cv::Vec3d n;   // 单位法向，指向“上”
  double d{0};   // 点 p 的离地高度 = n·p + d
  double inlier{0};
};

cv::Vec3d upVector(double pitch_deg);

// 在 depth 下部拟合地面（RANSAC + 内点 SVD 精修）。失败返回空。
std::optional<Plane> fitGround(const cv::Mat& depth, const cv::Matx33d& K, const cv::Vec3d& up, const Params& p,
                               std::mt19937& rng);

struct ScaleResult {
  double scale{1.0};
  std::string state{"default"};  // ok | hold | stale | default
  bool ground{false};            // 本帧地面有效（在合理范围内）
  double h_est{-1.0};            // 本帧地面到相机的距离（模型尺度，米），-1 未知
  double raw_scale{-1.0};        // 本帧 H / h_est，-1 未知
  double tilt_deg{-1.0};
  double inlier{-1.0};
  std::optional<Plane> plane;    // 本帧地面（模型尺度）；ground=true 时有效
};

// 逐帧尺度：s = camera_height / h_est，对数域滑动中位数 + 指数平滑。每路视频一个对象。
class ScaleTracker {
 public:
  explicit ScaleTracker(const Params& params);
  ScaleResult update(const cv::Mat& depth, const cv::Matx33d& K, double t_sec);
  void reset();

 private:
  Params p_;
  cv::Vec3d up_;
  std::deque<double> hist_;
  std::optional<double> log_s_;
  double t_ok_{0};
  std::mt19937 rng_;
};

struct Obstacles {
  // 0 左、1 中、2 右。nearest：Z 的 nearest_percentile 分位（米），没有足够障碍点时为 NaN。
  std::array<float, 3> nearest{kNoObstacle, kNoObstacle, kNoObstacle};
  std::array<int, 3> count{0, 0, 0};
  std::array<cv::Rect2f, 3> box;  // 各扇区障碍点在模型输入图中的外接框（校正后像素），count=0 时为空
  bool plane_used{false};
};

// depth 已是米制。plane 给出时（米制）用它算离地高度，否则按安装高度与俯仰（水平地面假设）。
Obstacles findObstacles(const cv::Mat& depth, const cv::Matx33d& K, const std::optional<Plane>& plane,
                        const Params& p);

// 对 v 中有限值求 q 分位（0~100，numpy 默认线性插值）。v 会被重排。
float percentile(std::vector<float>& v, double q);

struct DepthResult {
  cv::Mat depth;        // CV_32F 米制（已乘尺度），模型输入分辨率、校正后
  cv::Matx33d K;        // depth 的内参
  ScaleResult scale;
  Obstacles obstacles;
  float p5{0}, p95{0};  // 有限深度的 5/95 分位
};

// 一帧后处理：逆深度 → 米 → 尺度校正 → 障碍。tracker 为空时不做尺度校正（scale = 1）。
DepthResult postprocess(const std::vector<float>& inverse, const Params& p, const cv::Matx33d& K,
                        ScaleTracker* tracker, double t_sec);

// 伪彩（红近蓝远，TURBO），用于标注图。
cv::Mat colorizeDepth(const cv::Mat& depth, double dmin = 0.3, double dmax = 8.0);

}  // namespace mono_depth
