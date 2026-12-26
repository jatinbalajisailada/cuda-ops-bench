#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

// kernal program for preprocessing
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

// preprocessing program that will be called in tests/preprocess.py
torch::Tensor preprocess(torch::Tensor img){

  // checking whether the img tensor is on gpu and proper pixels or not
  TORCH_CHECK(img.is_cuda() && img.dtype() == torch::kUInt8 &&
            img.dim() == 3 && img.size(2) == 3);

  auto in = img.contiguous();

  int H = img.size(0); int W = img.size(1); // 0 & 1 are axis no.s

  // allocating vram for output
  auto out = torch::empty({3, H, W}, in.options().dtype(torch::kFloat32));

  dim3 block(16, 16), grid((W + 15) / 16, (H + 15) / 16);

  preprocessing_kernal<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(in.data_ptr<uint8_t>(), out.data_ptr<float>(), H, W);

  return out;
}

// pybind11 (included automatically via torch/extension.h)
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("preprocess", &preprocess);
}