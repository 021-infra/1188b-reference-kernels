#include <musa_runtime.h>
#include <stdint.h>

struct alignas(16) Float4 {
    float x, y, z, w;
};

__global__ void mul_scalar_vec4_kernel(const Float4* in, Float4* out, int64_t n4) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < n4; idx += stride) {
        Float4 v = in[idx];
        v.x = v.x * 2.0f;
        v.y = v.y * 2.0f;
        v.z = v.z * 2.0f;
        v.w = v.w * 2.0f;
        out[idx] = v;
    }
}

__global__ void mul_scalar_kernel(const float* in, float* out, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < n; idx += stride) {
        out[idx] = in[idx] * 2.0f;
    }
}

void launch_mul_scalar_fp32(const float* in, float* out, int64_t n) {
    if (n <= 0) return;
    const int block = 128;
    const bool aligned = (((uintptr_t)in & 15u) == 0u) && (((uintptr_t)out & 15u) == 0u);
    if (aligned && (n & 3) == 0) {
        int64_t n4 = n >> 2;
        int grid = (int)((n4 + block - 1) / block);
        if (grid > 8) grid = 8;
        if (grid < 1) grid = 1;
        mul_scalar_vec4_kernel<<<grid, block>>>(reinterpret_cast<const Float4*>(in),
                                                reinterpret_cast<Float4*>(out), n4);
    } else {
        int grid = (int)((n + block - 1) / block);
        if (grid > 8) grid = 8;
        if (grid < 1) grid = 1;
        mul_scalar_kernel<<<grid, block>>>(in, out, n);
    }
}
