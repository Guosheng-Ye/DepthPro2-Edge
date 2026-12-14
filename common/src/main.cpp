#include "engine.hpp"
#include "metrics.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <chrono>
#include <cctype>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
namespace md = mono_depth;
using Clock = std::chrono::steady_clock;

volatile std::sig_atomic_t stopping = 0;
void stopCapture(int) { stopping = 1; }

#ifdef DP2_TENSORRT
constexpr auto defaultModel = "models/dp2s_float.engine";
#else
constexpr auto defaultModel = "models/depthpro2-s_320x512_int16_nashm.hbm";
#endif

const char* keys =
  "{help h    |      | show usage }"
  "{@input    |      | source, or a compiled model followed by the source }"
  "{@source   |      | image, directory, video, camera index, /dev/videoN, RTSP URL or gst: pipeline ending in appsink }"
  "{demo      |      | run one generated test image and save PNGs to out/demo }"
  "{fx        |0     | rectified image focal length in pixels at source width }"
  "{camera    |      | camera calibration YAML or JSON for unrectified input }"
  "{crop      |      | center crop to model aspect ratio before resizing }"
  "{height    |0     | optional camera height in meters for ground scale correction with --camera }"
  "{warmup    |10    | warmup count }"
  "{frames    |0     | frame limit, zero reads until EOF }"
  "{bench     |0     | repeat first decoded frame N times }"
  "{eval      |      | compare against matching .ref files (raw float32 inverse depth) }"
  "{inverse-out|     | directory for raw float32 inverse depth frames (.bin) }"
  "{out       |      | save 16-bit depth in mm and a color preview here }"
  "{video-out |      | record color depth to .mp4 (mp4v) or .avi (MJPG) }"
  "{stream-out|      | send color depth through a GStreamer pipeline starting with appsrc }"
  "{fps       |0     | output frame rate, default source rate or 30 }"
#ifdef DP2_TENSORRT
  "{layers    |      | write TensorRT layer inspector JSON }"
#endif
  "{report    |      | write measurement JSON }";

std::string extension(const fs::path& path) {
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c){ return std::tolower(c); });
  return ext;
}

bool imageFile(const fs::path& path) {
  const auto ext = extension(path);
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp";
}

bool isDevice(const std::string& source) {
  return source.rfind("/dev/video", 0) == 0 || source.rfind("/dev/v4l/", 0) == 0 ||
         (!source.empty() && source.find_first_not_of("0123456789") == std::string::npos);
}

void openDevice(cv::VideoCapture& cap, const std::string& source, cv::Size size) {
  const auto path = source.front() == '/' ? source : "/dev/video" + source;
  if (!cap.open(path, cv::CAP_V4L2)) throw std::runtime_error("Cannot open V4L2 camera " + path);
  if (!size.empty()) {
    cap.set(cv::CAP_PROP_FRAME_WIDTH, size.width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, size.height);
  }
}

void openVideo(cv::VideoWriter& video, const fs::path& path, double fps, cv::Size size) {
  const auto ext = extension(path);
  if (ext != ".mp4" && ext != ".avi") throw std::invalid_argument("--video-out requires .mp4 or .avi");
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  const auto codec = ext == ".mp4" ? cv::VideoWriter::fourcc('m','p','4','v')
                                   : cv::VideoWriter::fourcc('M','J','P','G');
  if (!video.open(path.string(), codec, fps, size))
    throw std::runtime_error("Cannot record video. Check the output path and OpenCV encoder for " + ext);
}

int main(int argc, char** argv) try {
  cv::CommandLineParser args(argc, argv, keys);
  args.about(std::string("dp2_run [model] source --fx=PIXELS or --camera=cam.yaml\n") +
             "Default model: " + defaultModel + "\nTry: ./build/dp2_run --demo");
  if (args.has("help") || argc < 2) {
    args.printMessage();
    return args.has("help") ? 0 : 2;
  }
  const bool demo = args.has("demo");
  const auto first = args.get<std::string>("@input");
  const auto second = args.get<std::string>("@source");
  const auto source = second.empty() ? first : second;
  const std::string model = second.empty() ? defaultModel : first;
  const auto camera = args.get<std::string>("camera");
  auto dest = args.get<std::string>("out");
  const auto videoPath = args.get<std::string>("video-out");
  const auto streamOut = args.get<std::string>("stream-out");
  double fps = args.get<double>("fps");
  const auto inverseDir = args.get<std::string>("inverse-out");
  const auto report = args.get<std::string>("report");
  double fx = args.get<double>("fx");
  const double height = args.get<double>("height");
  const int bench = args.get<int>("bench"), warmup = args.get<int>("warmup");
  const int limit = bench > 0 ? bench : args.get<int>("frames");
  const bool eval = args.has("eval");
  if (!args.check()) { args.printErrors(); return 2; }
  if (!std::isfinite(fps) || fps < 0) throw std::invalid_argument("Expected a nonnegative --fps");
  if (demo && (!source.empty() || eval || !camera.empty() || fx != 0))
    throw std::invalid_argument("Run --demo without a source, calibration or evaluation data");
  if (!demo && source.empty()) throw std::invalid_argument("Provide a source or run --demo");
  if (!demo && (!std::isfinite(fx) || (camera.empty() ? fx <= 0 : fx != 0)))
    throw std::invalid_argument("Specify either --camera=calib.yaml or --fx=PIXELS");
  if (height < 0 || !std::isfinite(height) || (height > 0 && camera.empty()))
    throw std::invalid_argument("Height correction needs a calibrated camera");
  if (bench < 0 || limit < 0 || warmup < 0 || (eval && bench))
    throw std::invalid_argument("Use nonnegative counts and run --eval separately from --bench");
  cv::setNumThreads(2);
  if (second.empty() && !fs::is_regular_file(model))
    throw std::runtime_error("Missing default model: " + model +
                             ". Run from the project root or pass a model path before the source.");

  md::CameraModel cam;
  if (!camera.empty()) cam = md::CameraModel::fromYaml(YAML::LoadFile(camera));
  std::vector<fs::path> files;
  cv::VideoCapture cap;
  const bool gst = source.rfind("gst:", 0) == 0;
  const bool live = gst || isDevice(source) || source.find("://") != std::string::npos;
  if (demo) {
    if (dest.empty()) dest = "out/demo";
  } else if (!live && fs::is_directory(source)) {
    for (auto& f : fs::directory_iterator(source))
      if (f.is_regular_file() && imageFile(f.path())) files.push_back(f.path());
    std::sort(files.begin(), files.end());
  } else if (!live && imageFile(source)) {
    files.emplace_back(source);
  } else {
    if (eval) throw std::invalid_argument("--eval requires images paired with .ref files");
    if (isDevice(source)) {
      openDevice(cap, source, cam.image_size);
    } else if (gst) {
      if (!cap.open(source.substr(4), cv::CAP_GSTREAMER))
        throw std::runtime_error("Cannot open GStreamer input. Check plugins and end the BGR pipeline with appsink");
    } else {
      if (!live && !videoPath.empty() && fs::exists(videoPath) && fs::equivalent(source, videoPath))
        throw std::invalid_argument("Input video and --video-out must be different files");
      if (!cap.open(source)) throw std::runtime_error("Cannot open video or network stream");
    }
  }
  auto read = [&](size_t i, cv::Mat& bgr) {
    if (cap.isOpened()) {
      if (cap.read(bgr)) return true;
      if (live && !gst && !stopping) throw std::runtime_error("Camera or network stream stopped delivering frames");
      return false;
    }
    if (i >= files.size()) return false;
    bgr = cv::imread(files[i].string(), cv::IMREAD_COLOR);
    if (bgr.empty()) throw std::runtime_error("Cannot decode " + files[i].string());
    return true;
  };
  Engine engine(model);
#ifdef DP2_TENSORRT
  if (args.has("layers")) engine.inspect(args.get<std::string>("layers"));
#endif
  const int w = engine.width(), h = engine.height();
  cv::Mat bgr;
  if (demo) {
    fx = w;
    bgr.create(h, w, CV_8UC3);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x)
        bgr.at<cv::Vec3b>(y,x) = cv::Vec3b(255*x/w, 255*y/h, ((x/32 + y/32) % 2) ? 180 : 60);
    std::cout << "Synthetic input for a pipeline check. Saving depth PNGs to " << dest << '\n';
  } else if (!read(0, bgr)) {
    throw std::runtime_error("No frames");
  }
  if (camera.empty()) {
    cam.image_size = bgr.size();
    cam.P = cam.K = cv::Matx33d(fx, 0, bgr.cols * .5, 0, fx, bgr.rows * .5, 0, 0, 1);
  }
  md::Preprocessor pre(cam, {w,h}, args.has("crop"));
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
    if (bgr.type() != CV_8UC3) throw std::runtime_error("Expected an 8-bit BGR frame");
    if (!camera.empty()) {
      pre.toTensor(pre.rectify(bgr), tensor);
    } else {
      if (bgr.size() != cam.image_size) throw std::runtime_error("Input image size changed");
      pre.toTensor(pre.resizeRectified(bgr), tensor);
    }
  };
  preprocess();
  for (int i = 0; i < warmup; ++i) engine.infer(tensor, inverse);
  cv::VideoWriter video, stream;
  if (!videoPath.empty() || !streamOut.empty()) {
    if (!fps && cap.isOpened()) fps = cap.get(cv::CAP_PROP_FPS);
    if (!std::isfinite(fps) || fps <= 0) fps = 30;
    if (!streamOut.empty() && !stream.open(streamOut, cv::CAP_GSTREAMER, 0, fps, {w,h}))
      throw std::runtime_error("Cannot open --stream-out. Check the GStreamer appsrc pipeline and plugins");
    if (!videoPath.empty()) openVideo(video, videoPath, fps, {w,h});
  }
  std::signal(SIGINT, stopCapture);
  std::signal(SIGTERM, stopCapture);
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
    cv::Mat color;
    if (!dest.empty() || video.isOpened() || stream.isOpened()) color = md::colorizeDepth(result.depth);
    if (video.isOpened()) video.write(color);
    if (stream.isOpened()) stream.write(color);
    if (!dest.empty()) {
      cv::Mat mm;
      result.depth.convertTo(mm, CV_16U, 1000);
      mm.setTo(0, result.depth > 65.535);
      auto stem = (fs::path(dest)/cv::format("%06d",count)).string();
      if (!cv::imwrite(stem + "_mm.png",mm) ||
          !cv::imwrite(stem + "_color.png",color))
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
  } while (!stopping && (!limit || count < limit) && (bench || read(count,bgr)));
  video.release();
  stream.release();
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
