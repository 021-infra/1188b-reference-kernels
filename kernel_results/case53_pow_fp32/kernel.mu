#include <musa_runtime.h>
#include <cstdint>

__global__ void pow2_vec4_kernel(const float* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n4 = n >> 2;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (int64_t i = tid; i < n4; i += stride) {
        float4 v = reinterpret_cast<const float4*>(in)[i];
        v.x *= v.x;
        v.y *= v.y;
        v.z *= v.z;
        v.w *= v.w;
        reinterpret_cast<float4*>(out)[i] = v;
    }
    int64_t rem = n & 3;
    if (rem && blockIdx.x == 0 && threadIdx.x < rem) {
        int64_t idx = n - rem + threadIdx.x;
        float v = in[idx];
        out[idx] = v * v;
    }
}

__global__ void pow2_scalar_kernel(const float* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        float v = in[i];
        out[i] = v * v;
    }
}

void launch_pow2(const float* in, float* out, int64_t n) {
    if (n == 0) return;
    const int threads = 128;
    const bool aligned = ((reinterpret_cast<uintptr_t>(in) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(out) & 15) == 0);
    if (aligned && n >= 4) {
        int64_t n4 = n >> 2;
        int blocks = (int)((n4 + threads - 1) / threads);
        if (blocks > 256) blocks = 256;
        pow2_vec4_kernel<<<blocks, threads>>>(in, out, n);
    } else {
        int blocks = (int)((n + threads - 1) / threads);
        if (blocks > 256) blocks = 256;
        pow2_scalar_kernel<<<blocks, threads>>>(in, out, n);
    }
}
