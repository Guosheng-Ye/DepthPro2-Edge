#include "engine.hpp"
#include "metrics.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
namespace md = mono_depth;
using Clock = std::chrono::steady_clock;

const char* keys =
  "{help h    |      | show usage }"
  "{@engine   |      | compiled depth model }"
  "{@source   |      | image, image directory, video or RTSP URL }"
  "{fx        |0     | rectified image focal length in pixels at source width }"
  "{camera    |      | camera calibration YAML or JSON for unrectified input }"
  "{height    |0     | optional camera height in meters for ground scale correction with --camera }"
  "{warmup    |10    | warmup count }"
  "{frames    |0     | frame limit, zero reads until EOF }"
  "{bench     |0     | repeat first decoded frame N times }"
  "{eval      |      | compare against matching .ref files (raw float32 inverse depth) }"
  "{inverse-out|     | directory for raw float32 inverse depth frames (.bin) }"
  "{out       |      | save 16-bit depth in mm and a color preview here }"
#ifdef DP2_TENSORRT
  "{layers    |      | write TensorRT layer inspector JSON }"
#endif
  "{report    |      | write measurement JSON }";

bool imageFile(fs::path path) {
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c){ return std::tolower(c); });
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp";
}

int main(int argc, char** argv) try {
  cv::CommandLineParser args(argc, argv, keys);
  if (args.has("help") || argc < 3) {
    args.printMessage();
    return args.has("help") ? 0 : 2;
  }
  const auto source = args.get<std::string>("@source");
  const auto camera = args.get<std::string>("camera");
  const auto dest = args.get<std::string>("out");
  const auto inverseDir = args.get<std::string>("inverse-out");
  const auto report = args.get<std::string>("report");
  const double fx = args.get<double>("fx"), height = args.get<double>("height");
  const int bench = args.get<int>("bench"), warmup = args.get<int>("warmup");
  const int limit = bench > 0 ? bench : args.get<int>("frames");
  const bool eval = args.has("eval");
  if (!args.check()) { args.printErrors(); return 2; }
  if (!std::isfinite(fx) || (camera.empty() ? fx <= 0 : fx != 0))
    throw std::invalid_argument("Specify either --camera=calib.yaml or --fx=PIXELS");
  if (height < 0 || !std::isfinite(height) || (height > 0 && camera.empty()))
    throw std::invalid_argument("Height correction needs a calibrated camera");
  if (bench < 0 || limit < 0 || warmup < 0 || (eval && bench))
    throw std::invalid_argument("Use nonnegative counts and run --eval separately from --bench");
  cv::setNumThreads(2);

  std::vector<fs::path> files;
  cv::VideoCapture cap;
  const bool stream = source.find("://") != std::string::npos;
  if (!stream && fs::is_directory(source)) {
    for (auto& f : fs::directory_iterator(source))
      if (f.is_regular_file() && imageFile(f.path())) files.push_back(f.path());
    std::sort(files.begin(), files.end());
  } else if (!stream && imageFile(source)) {
    files.emplace_back(source);
  } else {
    if (eval || !cap.open(source)) throw std::runtime_error("Cannot open video or unsupported --eval source");
  }
  auto read = [&](size_t i, cv::Mat& bgr) {
    if (cap.isOpened()) return cap.read(bgr);
    if (i >= files.size()) return false;
    bgr = cv::imread(files[i].string(), cv::IMREAD_COLOR);
    if (bgr.empty()) throw std::runtime_error("Cannot decode " + files[i].string());
    return true;
  };
  cv::Mat bgr;
  if (!read(0, bgr)) throw std::runtime_error("No frames");
  Engine engine(args.get<std::string>("@engine"));
#ifdef DP2_TENSORRT
  if (args.has("layers")) engine.inspect(args.get<std::string>("layers"));
#endif
  const int w = engine.width(), h = engine.height();
  md::CameraModel cam;
  if (!camera.empty()) {
    cam = md::CameraModel::fromYaml(YAML::LoadFile(camera));
  } else {
    cam.image_size = bgr.size();
    cam.P = cam.K = cv::Matx33d(fx, 0, bgr.cols * .5, 0, fx, bgr.rows * .5, 0, 0, 1);
  }
  md::Preprocessor pre(cam, {w,h});
  const auto& K = pre.inputK();
  md::Params params;
  params.input_width = w;
  params.input_height = h;
  params.scale_correction = height > 0;
  if (height > 0) params.camera_height_m = height;
  params.validate();
  md::ScaleTracker tracker(params);
  if (!dest.empty()) fs::create_directories(dest);
  if (!inverseDir.empty()) fs::create_directories(inverseDir);

  std::vector<float> tensor, inverse;
  auto preprocess = [&] {
    if (!camera.empty()) {
      pre.toTensor(pre.rectify(bgr), tensor);
    } else {
      if (bgr.size() != cam.image_size) throw std::runtime_error("Input image size changed");
      cv::Mat small;
      if (bgr.size() == cv::Size(w,h)) small = bgr;
      else cv::resize(bgr, small, {w,h}, 0, 0, cv::INTER_AREA);
      pre.toTensor(small, tensor);
    }
  };
  preprocess();
  for (int i = 0; i < warmup; ++i) engine.infer(tensor, inverse);
  Timing inference, pipeline;
  Evaluation scores;
  int count = 0;
  std::uint64_t zeros = 0;
  auto start = Clock::now();
  do {
    auto t0 = Clock::now();
    preprocess();
    const auto inferMs = engine.infer(tensor, inverse);
    md::DepthResult result;
    if (height > 0) {
      const double seconds = std::chrono::duration<double>(t0 - start).count();
      result = md::postprocess(inverse, params, K, &tracker, seconds);
    } else {
      result.depth = md::inverseToDepth(inverse.data(), w, h, K(0,0));
      result.scale.state = "off";
    }
    auto t1 = Clock::now();
    inference.ms.push_back(inferMs);
    pipeline.ms.push_back(std::chrono::duration<float, std::milli>(t1-t0).count());
    for (float v : inverse) {
      if (!std::isfinite(v)) throw std::runtime_error("Non-finite inverse depth at frame " + std::to_string(count));
      if (v <= 0) ++zeros;
    }
    if (eval) scores.add(fs::path(files[count]).replace_extension(".ref").string(), inverse, K(0,0)/w);
    if (!inverseDir.empty()) {
      const auto file = fs::path(inverseDir) / cv::format("%06d.bin", count);
      std::ofstream raw(file, std::ios::binary);
      raw.write(reinterpret_cast<const char*>(inverse.data()), inverse.size() * sizeof(float));
      raw.close();
      if (!raw) throw std::runtime_error("Cannot save inverse depth to " + file.string());
    }
    if (!dest.empty()) {
      cv::Mat mm;
      result.depth.convertTo(mm, CV_16U, 1000);
      mm.setTo(0, result.depth > 65.535);
      auto stem = (fs::path(dest)/cv::format("%06d",count)).string();
      if (!cv::imwrite(stem + "_mm.png",mm) ||
          !cv::imwrite(stem + "_color.png",md::colorizeDepth(result.depth)))
        throw std::runtime_error("Cannot write depth images");
    }
    if (!bench && !eval) {
      std::cout << "frame=" << count << " scale=" << result.scale.scale << " state=" << result.scale.state;
      if (height > 0) {
        std::cout << " nearest_m=";
        for (float z : result.obstacles.nearest) std::cout << z << ' ';
      }
      std::cout << " center_m=" << (inverse[(h/2)*w + w/2] > 0 ? result.depth.at<float>(h/2,w/2) : 0.f) << '\n';
    }
    ++count;
  } while ((!limit || count < limit) && (bench || read(count,bgr)));
  double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
  cv::FileStorage json("report.json",cv::FileStorage::WRITE | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
  json << "width" << w << "height" << h << "fx" << K(0,0) << "frames" << count
       << "nonpositive" << static_cast<double>(zeros) << "loop_fps" << count/elapsed;
  inference.write(json,Engine::timingKey);
  pipeline.write(json,"pipeline");
  if (eval) scores.write(json);
  const auto data = json.releaseAndGetString();
  std::cout << data;
  if (!report.empty() && !(std::ofstream(report) << data)) throw std::runtime_error("Cannot write report");
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
