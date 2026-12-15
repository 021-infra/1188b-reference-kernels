#include <musa_runtime.h>
#include <cstdint>

__global__ void truediv_physical_kernel(const float* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = in[i] * 0.5f;
    }
}

__global__ void truediv_strided_kernel(const float* __restrict__ in, float* __restrict__ out,
                                       int64_t rows, int64_t cols,
                                       int64_t stride0, int64_t stride1,
                                       int64_t out_stride0, int64_t out_stride1) {
    int64_t c = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t r = blockIdx.y;
    if (c < cols && r < rows) {
        int64_t in_idx = r * stride0 + c * stride1;
        int64_t out_idx = r * out_stride0 + c * out_stride1;
        out[out_idx] = in[in_idx] * 0.5f;
    }
}

void launch_truediv_physical(const float* in, float* out, int64_t n) {
    const int block_size = 256;
    int grid_size = (int)((n + block_size - 1) / block_size);
    truediv_physical_kernel<<<grid_size, block_size>>>(in, out, n);
}

void launch_truediv_strided(const float* in, float* out,
                            int64_t rows, int64_t cols,
                            int64_t stride0, int64_t stride1,
                            int64_t out_stride0, int64_t out_stride1) {
    const int block_size = 256;
    dim3 grid((cols + block_size - 1) / block_size, rows);
    dim3 block(block_size);
    truediv_strided_kernel<<<grid, block>>>(in, out, rows, cols, stride0, stride1, out_stride0, out_stride1);
}
