#include <musa_runtime.h>
#include <cstdint>

__global__ void identity_u8_vec_kernel(const unsigned char* in,
                                       unsigned char* out,
                                       int64_t n) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t n8 = n >> 3;
    const unsigned long long* in8 = reinterpret_cast<const unsigned long long*>(in);
    unsigned long long* out8 = reinterpret_cast<unsigned long long*>(out);
    for (int64_t i = tid; i < n8; i += stride) {
        out8[i] = in8[i];
    }
    int64_t tail = n8 << 3;
    for (int64_t i = tail + tid; i < n; i += stride) {
        out[i] = in[i];
    }
}

__global__ void identity_u8_scalar_kernel(const unsigned char* in,
                                          unsigned char* out,
                                          int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        out[i] = in[i];
    }
}

void launch_identity_u8(const unsigned char* in, unsigned char* out, int64_t n) {
    const int threads = 128;
    bool aligned = ((reinterpret_cast<uintptr_t>(in) & 7u) == 0) &&
                   ((reinterpret_cast<uintptr_t>(out) & 7u) == 0);
    if (aligned) {
        int64_t work = (n + 7) >> 3;
        int blocks = (int)((work + threads - 1) / threads);
        if (blocks < 1) blocks = 1;
        identity_u8_vec_kernel<<<blocks, threads>>>(in, out, n);
    } else {
        int blocks = (int)((n + threads - 1) / threads);
        if (blocks < 1) blocks = 1;
        identity_u8_scalar_kernel<<<blocks, threads>>>(in, out, n);
    }
}
