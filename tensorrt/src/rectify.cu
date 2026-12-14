#include "rectify.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace {
void check(cudaError_t code) {
  if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

__device__ uchar3 pixel(const uchar3* src, int w, int h, int x, int y) {
  return (unsigned(x)<unsigned(w) && unsigned(y)<unsigned(h))
      ? src[y*w+x] : make_uchar3(0,0,0);
}

// CV_16SC2 maps store integer corners and two packed 5-bit fractions.
__device__ int3 sample(const uchar3* src, int w, int h, short2 p, unsigned f) {
  const int dx=f&31, dy=f>>5;
  int3 sum=make_int3(512,512,512);
  #pragma unroll
  for (int j=0; j<2; ++j) {
    #pragma unroll
    for (int i=0; i<2; ++i) {
      const int a=(i?dx:32-dx)*(j?dy:32-dy);
      uchar3 v=pixel(src,w,h,p.x+i,p.y+j);
      sum.x+=v.x*a; sum.y+=v.y*a; sum.z+=v.z*a;
    }
  }
  return make_int3(sum.x>>10,sum.y>>10,sum.z>>10);
}

// 2x covers two full pixels. 2.5x alternates weights 2:2:1 and 1:2:2.
template<int Scale2>
__global__ void rectify(const uchar3* src, const short2* map, const unsigned short* fractions,
                        uchar3* dst, int w, int h) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
  if (x>=w || y>=h) return;
  const int sw=w*Scale2/2, sh=h*Scale2/2;
  constexpr int taps=(Scale2+1)/2, denom=Scale2*Scale2;
  int3 sum=make_int3(denom/2,denom/2,denom/2);
  #pragma unroll
  for (int j=0; j<taps; ++j) {
    #pragma unroll
    for (int i=0; i<taps; ++i) {
      int n=(y*Scale2/2+j)*sw+x*Scale2/2+i;
      int3 v=sample(src,sw,sh,map[n],fractions[n]);
      int a=(Scale2==5 && i==((x&1)?0:2) ? 1 : 2)
           *(Scale2==5 && j==((y&1)?0:2) ? 1 : 2);
      sum.x+=a*v.x; sum.y+=a*v.y; sum.z+=a*v.z;
    }
  }
  dst[y*w+x]=make_uchar3(sum.x/denom,sum.y/denom,sum.z/denom);
}
}

void Rectifier::Free::operator()(void* ptr) const { cudaFree(ptr); }

Rectifier::Memory Rectifier::allocate(size_t bytes) {
  void* ptr;
  check(cudaMalloc(&ptr,bytes));
  return Memory(ptr);
}

Rectifier::Rectifier(const cv::Mat& map, const cv::Mat& fractions, cv::Size output)
    : size_(map.size()), small_(output,CV_8UC3), map_(allocate(map.total()*4)),
      fractions_(allocate(map.total()*2)), pixels_(allocate(map.total()*3)), out_(allocate(small_.total()*3)) {
  check(cudaMemcpy(map_.get(),map.data,map.total()*4,cudaMemcpyHostToDevice));
  check(cudaMemcpy(fractions_.get(),fractions.data,map.total()*2,cudaMemcpyHostToDevice));
}

const cv::Mat& Rectifier::apply(const cv::Mat& bgr) {
  if (bgr.size()!=size_ || bgr.type()!=CV_8UC3)
    throw std::invalid_argument("BGR image size must match camera calibration");
  auto stream=cudaStreamPerThread;
  const int w=small_.cols,h=small_.rows;
  dim3 block(32,8), grid((w+31)/32,(h+7)/8);
  check(cudaMemcpy2DAsync(pixels_.get(),bgr.cols*3,bgr.data,bgr.step,bgr.cols*3,bgr.rows,
                          cudaMemcpyHostToDevice,stream));
  auto src=static_cast<uchar3*>(pixels_.get()), dst=static_cast<uchar3*>(out_.get());
  auto map=static_cast<short2*>(map_.get());
  auto fractions=static_cast<unsigned short*>(fractions_.get());
  if (size_.width==2*w)
    rectify<4><<<grid,block,0,stream>>>(src,map,fractions,dst,w,h);
  else
    rectify<5><<<grid,block,0,stream>>>(src,map,fractions,dst,w,h);
  check(cudaGetLastError());
  check(cudaMemcpyAsync(small_.data,dst,small_.total()*3,cudaMemcpyDeviceToHost,stream));
  check(cudaStreamSynchronize(stream));
  return small_;
}
