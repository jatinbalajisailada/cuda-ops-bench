#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <assert.h>

#define TILE_WIDTH 32

__global__ void tiled_mat_mul_kernel(const float* A, const float* B, float* C,
                                     int N1, int N2, int N3)
{
    // Ensure that TILE_WIDTH = BLOCK_SIZE
    assert(TILE_WIDTH == blockDim.x);
    assert(TILE_WIDTH == blockDim.y);

    int by = blockIdx.y;
    int bx = blockIdx.x;

    int ty = threadIdx.y;
    int tx = threadIdx.x;

    // Working on C[i,j]
    int i = TILE_WIDTH * by + ty;
    int j = TILE_WIDTH * bx + tx;

    __shared__ float sh_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float sh_B[TILE_WIDTH][TILE_WIDTH];

    float value = 0;

    int phases = (N2 + TILE_WIDTH - 1) / TILE_WIDTH;

    for (int phase = 0; phase < phases; phase++)
    {
        if ((i < N1) && ((phase * TILE_WIDTH + tx) < N2))
            sh_A[ty][tx] = A[i * N2 + phase * TILE_WIDTH + tx];
        else
            sh_A[ty][tx] = 0.0f;

        if (((phase * TILE_WIDTH + ty) < N2) && (j < N3))
            sh_B[ty][tx] = B[(phase * TILE_WIDTH + ty) * N3 + j];
        else
            sh_B[ty][tx] = 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; k++)
            value += sh_A[ty][k] * sh_B[k][tx];
        __syncthreads();
    }

    if ((i < N1) && (j < N3))
        C[i * N3 + j] = value;
}

torch::Tensor matmul(torch::Tensor a, torch::Tensor b) {

    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.dtype() == torch::kFloat32 && b.dtype() == torch::kFloat32,
                "inputs must be float32");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0),
                "shapes must be (N1 x N2) and (N2 x N3)");

    auto x = a.contiguous();
    auto y = b.contiguous();
    
    int N1 = x.size(0), N2 = x.size(1), N3 = y.size(1);

    auto out = torch::empty({N1, N3}, x.options());

    dim3 block(TILE_WIDTH, TILE_WIDTH);
    dim3 grid((N3 + TILE_WIDTH - 1) / TILE_WIDTH,
              (N1 + TILE_WIDTH - 1) / TILE_WIDTH);

    tiled_mat_mul_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), out.data_ptr<float>(),
        N1, N2, N3);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("matmul", &matmul);
}