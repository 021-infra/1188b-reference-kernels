#include <musa_runtime.h>
#include <stdint.h>

__global__ void log_float4_kernel(const float* __restrict__ in, float* __restrict__ out, int64_t n4, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* out4 = reinterpret_cast<float4*>(out);
    for (int64_t i = idx; i < n4; i += stride) {
        float4 v = in4[i];
        v.x = logf(v.x);
        v.y = logf(v.y);
        v.z = logf(v.z);
        v.w = logf(v.w);
        out4[i] = v;
    }
    int64_t tail = n4 * 4;
    for (int64_t i = tail + idx; i < n; i += stride) {
        out[i] = logf(in[i]);
    }
}

__global__ void log_float_kernel(const float* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        out[i] = logf(in[i]);
    }
}

__global__ void log_double_kernel(const double* __restrict__ in, double* __restrict__ out, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        out[i] = log(in[i]);
    }
}

void launch_log_impl(const float* in, float* out, int64_t n) {
    const int block = 256;
    bool aligned = ((reinterpret_cast<uintptr_t>(in) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(out) & 15) == 0);
    if (aligned && n >= 4) {
        int64_t n4 = n / 4;
        int64_t grid64 = (n4 + block - 1) / block;
        if (grid64 < 1) grid64 = 1;
        if (grid64 > 65535) grid64 = 65535;
        log_float4_kernel<<<(unsigned)grid64, block>>>(in, out, n4, n);
    } else {
        int64_t grid64 = (n + block - 1) / block;
        if (grid64 < 1) grid64 = 1;
        if (grid64 > 65535) grid64 = 65535;
        log_float_kernel<<<(unsigned)grid64, block>>>(in, out, n);
    }
}

void launch_log_impl(const double* in, double* out, int64_t n) {
    const int block = 256;
    int64_t grid64 = (n + block - 1) / block;
    if (grid64 < 1) grid64 = 1;
    if (grid64 > 65535) grid64 = 65535;
    log_double_kernel<<<(unsigned)grid64, block>>>(in, out, n);
}

template <typename scalar_t>
void launch_log(const scalar_t* in, scalar_t* out, int64_t n) {
    launch_log_impl(in, out, n);
}

template void launch_log<float>(const float* in, float* out, int64_t n);
template void launch_log<double>(const double* in, double* out, int64_t n);
