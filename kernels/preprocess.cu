#include <torch/extension.h>

// kernal algo for preprocessing
__global__ void preprocessing_kernal (const uint8_t* in, float* out, int H, int W) {

  // 2d grid 2d block with each block having 16x16 threads
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  // out-of-index safety check
  if (x >= W || y >= H){
    return;
  }

  // gpu has 1d memory (row-major conv.)
  size_t p = (size_t)y * W + x;

  // in arr dimension to out arr dimension conversion and normalising (diving by 255 32-bit float)
  for (int c = 0; c < 3; c++){
    out[p + (size_t)c * H * W] = (in[p * 3 + (size_t)c]) / 255.0f;
  }
}