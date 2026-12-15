#include <musa_runtime.h>
#include <stdint.h>

__global__ void exp_fp32_scalar_kernel(const float* __restrict__ in,
                                       float* __restrict__ out,
                                       int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = idx; i < n; i += stride) {
    out[i] = expf(in[i]);
  }
}

__global__ void exp_fp32_vec4_kernel(const float* __restrict__ in,
                                     float* __restrict__ out,
                                     int64_t n, int64_t n4) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t stride = (int64_t)gridDim.x * blockDim.x;
  const float4* in4 = reinterpret_cast<const float4*>(in);
  float4* out4 = reinterpret_cast<float4*>(out);
  for (int64_t i = idx; i < n4; i += stride) {
    float4 v = in4[i];
    float4 r;
    r.x = expf(v.x);
    r.y = expf(v.y);
    r.z = expf(v.z);
    r.w = expf(v.w);
    out4[i] = r;
  }
  int64_t tail = n - n4 * 4;
  if (idx < tail) {
    int64_t j = n4 * 4 + idx;
    out[j] = expf(in[j]);
  }
}

void launch_exp_fp32(const float* in, float* out, int64_t n) {
  if (n <= 0) return;
  const int block = 256;
  bool aligned = (((uintptr_t)in & 15u) == 0) && (((uintptr_t)out & 15u) == 0);
  if (aligned) {
    int64_t n4 = n / 4;
    int grid = (int)((n4 + block - 1) / block);
    if (grid < 1) grid = 1;
    if (grid > 4096) grid = 4096;
    exp_fp32_vec4_kernel<<<grid, block>>>(in, out, n, n4);
  } else {
    int grid = (int)((n + block - 1) / block);
    if (grid < 1) grid = 1;
    if (grid > 4096) grid = 4096;
    exp_fp32_scalar_kernel<<<grid, block>>>(in, out, n);
  }
}
