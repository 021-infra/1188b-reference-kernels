#include <musa_runtime.h>
#include <stdint.h>

__global__ void add_scalar_vec4_kernel(const float* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t n4 = n >> 2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* out4 = reinterpret_cast<float4*>(out);
    for (int64_t i = idx; i < n4; i += stride) {
        float4 v = in4[i];
        v.x += 1.0f;
        v.y += 1.0f;
        v.z += 1.0f;
        v.w += 1.0f;
        out4[i] = v;
    }
    for (int64_t i = (n4 << 2) + idx; i < n; i += stride) {
        out[i] = in[i] + 1.0f;
    }
}

__global__ void add_scalar_scalar_kernel(const float* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        out[i] = in[i] + 1.0f;
    }
}

void launch_add_scalar_float(const float* in, float* out, int64_t n) {
    if (n <= 0) return;
    const int threads = 256;
    bool aligned = ((reinterpret_cast<uintptr_t>(in) & 15) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15) == 0);
    if (aligned) {
        int64_t vec_count = n >> 2;
        int blocks = (int)((vec_count + threads - 1) / threads);
        if (blocks < 1) blocks = 1;
        add_scalar_vec4_kernel<<<blocks, threads>>>(in, out, n);
    } else {
        int blocks = (int)((n + threads - 1) / threads);
        if (blocks < 1) blocks = 1;
        add_scalar_scalar_kernel<<<blocks, threads>>>(in, out, n);
    }
}
