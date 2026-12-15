#include <musa_runtime.h>
#include <stdint.h>

__global__ void cast_long_to_float_kernel(const int64_t* in,
                                          float* out,
                                          int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (; idx < n; idx += stride) {
        out[idx] = (float)in[idx];
    }
}

void launch_cast_long_to_float(const int64_t* in, float* out, int64_t n) {
    if (n <= 0) return;
    const int block = 128;
    int64_t blocks64 = (n + block - 1) / block;
    int blocks = (int)(blocks64 > 64 ? 64 : blocks64);
    if (blocks < 1) blocks = 1;
    cast_long_to_float_kernel<<<blocks, block>>>(in, out, n);
}
