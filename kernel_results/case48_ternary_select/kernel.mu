#include <musa_runtime.h>
#include <stdint.h>

__global__ void select_vec4_kernel(const unsigned char* __restrict__ cond,
                                   const float* __restrict__ a,
                                   const float* __restrict__ b,
                                   float* __restrict__ out,
                                   int64_t n) {
    int64_t vec_n = n >> 2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const unsigned int* c4 = reinterpret_cast<const unsigned int*>(cond);
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4* o4 = reinterpret_cast<float4*>(out);

    for (; idx < vec_n; idx += stride) {
        unsigned int cp = c4[idx];
        float4 va = a4[idx];
        float4 vb = b4[idx];
        float4 vo;
        vo.x = (cp & 0xFFu) ? va.x : vb.x;
        vo.y = ((cp >> 8) & 0xFFu) ? va.y : vb.y;
        vo.z = ((cp >> 16) & 0xFFu) ? va.z : vb.z;
        vo.w = ((cp >> 24) & 0xFFu) ? va.w : vb.w;
        o4[idx] = vo;
    }

    int64_t tail_start = vec_n << 2;
    if (blockIdx.x == 0) {
        for (int64_t j = tail_start + threadIdx.x; j < n; j += blockDim.x) {
            out[j] = cond[j] ? a[j] : b[j];
        }
    }
}

__global__ void select_scalar_kernel(const unsigned char* __restrict__ cond,
                                     const float* __restrict__ a,
                                     const float* __restrict__ b,
                                     float* __restrict__ out,
                                     int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; idx < n; idx += stride) {
        out[idx] = cond[idx] ? a[idx] : b[idx];
    }
}

void launch_select(const unsigned char* cond, const float* a, const float* b,
                   float* out, int64_t n) {
    if (n <= 0) return;
    const int block = 256;
    bool aligned = (n % 4 == 0) &&
                   ((reinterpret_cast<uintptr_t>(a) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(b) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(out) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(cond) & 3) == 0);

    if (aligned) {
        int64_t vec_n = n / 4;
        int grid = (int)((vec_n + block - 1) / block);
        if (grid < 1) grid = 1;
        if (grid > 65535) grid = 65535;
        select_vec4_kernel<<<grid, block>>>(cond, a, b, out, n);
    } else {
        int grid = (int)((n + block - 1) / block);
        if (grid < 1) grid = 1;
        if (grid > 65535) grid = 65535;
        select_scalar_kernel<<<grid, block>>>(cond, a, b, out, n);
    }
}
