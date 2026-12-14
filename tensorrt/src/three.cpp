// Independent H.264 decoders, latest-frame queues and TensorRT streams per camera.
#include "engine.hpp"
#ifdef DP2_CUDA_RECTIFY
#include "rectify.hpp"
#include <opencv2/calib3d.hpp>
#endif
#include "mono_depth/mono_depth.hpp"
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <mutex>
#include <thread>

namespace md = mono_depth;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;
using Time = Clock::time_point;

struct Frame {
  cv::Mat bgr;
  Time due;
};

struct Channel {
  std::string name;
  Engine& engine;
  cv::VideoCapture capture;
  md::Preprocessor pre;
#ifdef DP2_CUDA_RECTIFY
  std::unique_ptr<Rectifier> fast;
#endif
  double warmupDiff = -1;
  md::Params params;
  md::ScaleTracker scale;
  std::mutex mutex;
  std::condition_variable updated;
  Frame slot;
  bool done = false;
  int dropped = 0, decoded = 0;
  std::vector<double> times;
  std::vector<float> latency, compute, prepare, reconstruct;
  int ground = 0;
  float lastCenter = 0;

  static md::Params settings(const Engine& network, double height) {
    md::Params p;
    p.input_width = network.width();
    p.input_height = network.height();
    p.camera_height_m = height;
    p.scale_correction = height > 0;
    return p;
  }

  Channel(const fs::path& dir, std::string id, Engine& network)
      : Channel(dir,id,network,YAML::LoadFile((dir/(id+".yaml")).string())) {}

  Channel(const fs::path& dir, std::string id, Engine& network, const YAML::Node& yaml)
      : Channel(dir,id,network,md::CameraModel::fromYaml(yaml),yaml["camera_height_m"].as<double>(0.0)) {}

  Channel(const fs::path& dir, std::string id, Engine& network, const md::CameraModel& camera, double height)
      : name(std::move(id)), engine(network), pre(camera,{network.width(),network.height()}),
        params(settings(network,height)), scale(params) {
#ifdef DP2_CUDA_RECTIFY
    const cv::Size target(network.width(),network.height());
    if (camera.image_size==target*2 || camera.image_size*2==target*5) {
      cv::Mat map, fractions;
      cv::initUndistortRectifyMap(cv::Mat(camera.K),cv::Mat(camera.dist),cv::Mat(camera.R),
                                  cv::Mat(camera.P),camera.image_size,CV_16SC2,map,fractions);
      fast=std::make_unique<Rectifier>(map,fractions,target);
    }
#endif
    const auto file = (dir / (name+".mp4")).string();
    const auto pipeline = "filesrc location=\"" + file + "\" ! qtdemux ! h264parse ! "
      "nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
      "video/x-raw,format=BGR ! appsink sync=false max-buffers=2 drop=false";
    if (!capture.open(pipeline, cv::CAP_GSTREAMER))
      throw std::runtime_error("Cannot start H.264 decoder: " + name);
  }

  void feed(Time start, int seconds, int fps, int index) {
    // Stagger source clocks by one third of a period. Never queue old frames.
    const int count = seconds * fps;
    for (int i = 0; i < count; ++i) {
      const auto due = start + std::chrono::duration_cast<Clock::duration>(Seconds((i+index/3.)/fps));
      std::this_thread::sleep_until(due);
      cv::Mat frame;
      if (!capture.read(frame)) throw std::runtime_error(name + ": short video at " + std::to_string(i));
      std::lock_guard<std::mutex> lock(mutex);
      if (i >= 2*fps) {
        ++decoded;
        if (!slot.bgr.empty()) ++dropped;
      }
      slot = {std::move(frame), due};
      updated.notify_one();
    }
  }

  void process(Time begin, Time end) {
    std::vector<float> x, y;
    while (true) {
      Frame frame;
      {
        std::unique_lock<std::mutex> lock(mutex);
        updated.wait(lock, [&]{ return done || !slot.bgr.empty(); });
        if (slot.bgr.empty()) break;
        frame = std::move(slot);
      }
      auto t0 = Clock::now();
#ifdef DP2_CUDA_RECTIFY
      if (fast) {
        const auto& rect=fast->apply(frame.bgr);
        if (warmupDiff<0) warmupDiff=cv::norm(rect,pre.rectify(frame.bgr),cv::NORM_INF);
        pre.toTensor(rect,x);
      } else
#endif
        pre.toTensor(pre.rectify(frame.bgr),x);
      auto t1 = Clock::now();
      float ms = engine.infer(x, y);
      auto t3 = Clock::now();
      cv::Mat depth;
      bool hasGround = false;
      if (params.scale_correction) {
        auto result = md::postprocess(y, params, pre.inputK(), &scale,
                                      Seconds(frame.due.time_since_epoch()).count());
        depth = result.depth;
        hasGround = result.scale.ground;
      } else {
        depth = md::inverseToDepth(y.data(), engine.width(), engine.height(), pre.inputK()(0,0));
      }
      if (!cv::checkRange(depth)) throw std::runtime_error(name+": non-finite depth");
      lastCenter = depth.at<float>(depth.rows/2, depth.cols/2);
      auto finish = Clock::now();
      if (finish < begin || finish >= end) continue;
      times.push_back(Seconds(finish-begin).count());
      latency.push_back(1000 * Seconds(finish-frame.due).count());
      compute.push_back(ms);
      prepare.push_back(1000 * Seconds(t1-t0).count());
      reconstruct.push_back(1000 * Seconds(finish-t3).count());
      ground += hasGround;
    }
  }

  void write(cv::FileStorage& out, int seconds) {
    if (times.empty()) throw std::runtime_error(name+": no depth frames");
    // Consider all one-second windows inside the measured interval, including its ends.
    int worst = int(std::lower_bound(times.begin(), times.end(), 1.)-times.begin());
    double maxGap = std::max(times.front(), seconds-times.back());
    for (size_t i=0; i<times.size(); ++i) {
      if (i) maxGap = std::max(maxGap,times[i]-times[i-1]);
      if (times[i]+1 <= seconds) {
        auto after = std::upper_bound(times.begin()+i, times.end(), times[i]+1);
        worst = std::min(worst,int(after-times.begin()-i-1));
      }
    }
    out << name << "{" << "decoded" << decoded << "replaced" << dropped
        << "width" << engine.width() << "height" << engine.height()
        << "outputs" << int(times.size()) << "fps" << times.size()/double(seconds)
        << "min_sliding_1s" << worst << "max_gap_ms" << 1000*maxGap
        << "latency_p50_ms" << md::percentile(latency,50)
        << "latency_p95_ms" << md::percentile(latency,95)
        << "cuda_first_max_abs_diff" << warmupDiff
        << "pre_p50_ms" << md::percentile(prepare,50)
        << "gpu_p50_ms" << md::percentile(compute,50)
        << "post_p50_ms" << md::percentile(reconstruct,50)
        << "ground_frames" << ground << "last_center_m" << lastCenter << "}";
  }
};

int main(int argc, char** argv) try {
  if (argc!=7) {
    std::cerr << "Usage: dp2_three sides.engine front.engine input_dir seconds fps report.json\n";
    return 2;
  }
  const int seconds=std::stoi(argv[4]), fps=std::stoi(argv[5]);
  if (seconds<1 || fps<1) throw std::invalid_argument("Expected positive duration and rate");
  cv::setNumThreads(1);
  Engine lhs(argv[1]), rhs(argv[1]), front(argv[2]);
  const fs::path dir=argv[3];
  Channel left(dir,"left",lhs), right(dir,"right",rhs), forward(dir,"front",front);
  Channel* channels[]={&left,&right,&forward};
  std::vector<std::future<void>> workers, readers;
  auto start=Clock::now()+std::chrono::milliseconds(100);
  auto begin=start+std::chrono::seconds(2), end=begin+std::chrono::seconds(seconds);
  for (int i=0; i<3; ++i) {
    auto* c=channels[i];
    readers.push_back(std::async(std::launch::async,[&,c,i]{
      c->feed(start,seconds+2,fps,i);
    }));
    workers.push_back(std::async(std::launch::async,[&,c]{c->process(begin,end);}));
  }
  std::this_thread::sleep_until(begin);
  auto cpu=std::clock();
  std::this_thread::sleep_until(end);
  const double cores=double(std::clock()-cpu)/CLOCKS_PER_SEC/seconds;
  for (auto& r:readers) r.wait();
  for (auto* c:channels) {
    std::lock_guard<std::mutex> lock(c->mutex);
    c->done=true;
    c->updated.notify_one();
  }
  for (auto& r:readers) r.get();
  for (auto& w:workers) w.get();
  cv::FileStorage json("report.json",cv::FileStorage::WRITE | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
  json << "seconds" << seconds << "source_fps" << fps << "cpu_cores" << cores;
  for (auto* c:channels) c->write(json,seconds);
  auto data=json.releaseAndGetString();
  std::cout << data;
  if (!(std::ofstream(argv[6]) << data)) throw std::runtime_error("Cannot write report");
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
