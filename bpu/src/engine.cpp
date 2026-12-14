#include "engine.hpp"

#include <hobot/dnn/hb_dnn.h>
#include <hobot/hb_ucp.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace {

void check(int code, const char* what) {
  if (code != 0) throw std::runtime_error(std::string(what) + " failed with code " + std::to_string(code));
}

// 每一维的字节步长；SDK 给 -1（动态）时按致密补齐。
std::array<std::int64_t, 4> strides(const hbDNNTensorProperties& p) {
  std::array<std::int64_t, 4> s{};
  std::int64_t dense = sizeof(float);
  for (int d = 3; d >= 0; --d) {
    s[d] = p.stride[d] > 0 ? p.stride[d] : dense;
    dense = s[d] * p.validShape.dimensionSize[d];
  }
  return s;
}

}  // namespace

struct Engine::Impl {
  hbDNNPackedHandle_t packed{nullptr};
  hbDNNHandle_t model{nullptr};
  hbDNNTensor input{}, output{};
  std::array<std::int64_t, 4> in_stride{}, out_stride{};
  ~Impl() {
    if (input.sysMem.virAddr) hbUCPFree(&input.sysMem);
    if (output.sysMem.virAddr) hbUCPFree(&output.sysMem);
    if (packed) hbDNNRelease(packed);
  }
};

Engine::Engine(const std::string& hbm_path) : impl_(std::make_unique<Impl>()) {
  const char* file = hbm_path.c_str();
  check(hbDNNInitializeFromFiles(&impl_->packed, &file, 1), "hbDNNInitializeFromFiles");
  const char** names = nullptr;
  int32_t count = 0;
  check(hbDNNGetModelNameList(&names, &count, impl_->packed), "hbDNNGetModelNameList");
  if (count < 1) throw std::runtime_error("no model in " + hbm_path);
  check(hbDNNGetModelHandle(&impl_->model, impl_->packed, names[0]), "hbDNNGetModelHandle");
  int32_t n_in = 0, n_out = 0;
  check(hbDNNGetInputCount(&n_in, impl_->model), "hbDNNGetInputCount");
  check(hbDNNGetOutputCount(&n_out, impl_->model), "hbDNNGetOutputCount");
  if (n_in != 1 || n_out != 1) throw std::runtime_error(hbm_path + ": expected exactly one input and one output");
  check(hbDNNGetInputTensorProperties(&impl_->input.properties, impl_->model, 0), "hbDNNGetInputTensorProperties");
  check(hbDNNGetOutputTensorProperties(&impl_->output.properties, impl_->model, 0), "hbDNNGetOutputTensorProperties");
  for (auto* t : {&impl_->input, &impl_->output}) {
    if (t->properties.validShape.numDimensions != 4) throw std::runtime_error(hbm_path + ": tensors must be 4-D");
    if (t->properties.tensorType != HB_DNN_TENSOR_TYPE_F32) throw std::runtime_error(hbm_path + ": tensors must be float32");
  }
  for (int d = 0; d < 4; ++d) {
    in_dims_[d] = impl_->input.properties.validShape.dimensionSize[d];
    out_dims_[d] = impl_->output.properties.validShape.dimensionSize[d];
  }
  if (in_dims_[0]!=1 || in_dims_[1]!=3 || height()<=0 || width()<=0 ||
      out_dims_!=std::array<std::int64_t,4>{1,1,height(),width()} ||
      impl_->input.properties.stride[3]>4 || impl_->output.properties.stride[3]>4)
    throw std::runtime_error("Expected contiguous rows in NCHW image[1,3,H,W] and inverse_depth[1,1,H,W]");
  impl_->in_stride = strides(impl_->input.properties);
  impl_->out_stride = strides(impl_->output.properties);
  const auto bytes = [](const hbDNNTensorProperties& p, const std::array<std::int64_t, 4>& s) {
    return std::max<std::int64_t>(p.alignedByteSize, s[0] * p.validShape.dimensionSize[0]);
  };
  check(hbUCPMallocCached(&impl_->input.sysMem, bytes(impl_->input.properties, impl_->in_stride), 0), "hbUCPMallocCached(input)");
  check(hbUCPMallocCached(&impl_->output.sysMem, bytes(impl_->output.properties, impl_->out_stride), 0), "hbUCPMallocCached(output)");
  std::memset(impl_->input.sysMem.virAddr, 0, impl_->input.sysMem.memSize);
}

Engine::~Engine() = default;

float Engine::infer(const std::vector<float>& input, std::vector<float>& output) {
  const auto start = std::chrono::steady_clock::now();
  const auto& D = in_dims_;
  if (static_cast<std::int64_t>(input.size()) != D[0] * D[1] * D[2] * D[3]) throw std::invalid_argument("BPU input size mismatch");
  // 致密 → 张量布局（每行 W 个 float 连续）
  auto* dst = static_cast<std::uint8_t*>(impl_->input.sysMem.virAddr);
  const auto& s = impl_->in_stride;
  const float* src = input.data();
  for (std::int64_t n = 0; n < D[0]; ++n)
    for (std::int64_t c = 0; c < D[1]; ++c)
      for (std::int64_t h = 0; h < D[2]; ++h, src += D[3])
        std::memcpy(dst + n * s[0] + c * s[1] + h * s[2], src, static_cast<std::size_t>(D[3]) * sizeof(float));
  check(hbUCPMemFlush(&impl_->input.sysMem, HB_SYS_MEM_CACHE_CLEAN), "hbUCPMemFlush(input)");
  hbUCPTaskHandle_t task = nullptr;
  hbDNNTensor* out_ptr = &impl_->output;
  check(hbDNNInferV2(&task, out_ptr, &impl_->input, impl_->model), "hbDNNInferV2");
  hbUCPSchedParam sched{};
  HB_UCP_INITIALIZE_SCHED_PARAM(&sched);
  sched.backend = HB_UCP_BPU_CORE_ANY;
  int code = hbUCPSubmitTask(task, &sched);
  if (code == 0) code = hbUCPWaitTaskDone(task, 2000);
  hbUCPReleaseTask(task);
  check(code, "BPU task");
  check(hbUCPMemFlush(&impl_->output.sysMem, HB_SYS_MEM_CACHE_INVALIDATE), "hbUCPMemFlush(output)");
  const auto& O = out_dims_;
  const auto& t = impl_->out_stride;
  output.resize(static_cast<std::size_t>(O[0] * O[1] * O[2] * O[3]));
  const auto* base = static_cast<const std::uint8_t*>(impl_->output.sysMem.virAddr);
  float* o = output.data();
  for (std::int64_t n = 0; n < O[0]; ++n)
    for (std::int64_t c = 0; c < O[1]; ++c)
      for (std::int64_t h = 0; h < O[2]; ++h, o += O[3])
        std::memcpy(o, base + n * t[0] + c * t[1] + h * t[2], static_cast<std::size_t>(O[3]) * sizeof(float));
  return std::chrono::duration<float,std::milli>(std::chrono::steady_clock::now()-start).count();
}
