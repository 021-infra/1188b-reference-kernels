#include <musa_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float bf16_to_float(uint16_t v) {
    union { uint32_t u; float f; } p;
    p.u = (uint32_t)v << 16;
    return p.f;
}

__device__ __forceinline__ uint16_t float_to_bf16(float f) {
    union { float f; uint32_t u; } p;
    p.f = f;
    uint32_t u = p.u;
    uint32_t rounding_bias = ((u >> 16) & 1) + 0x7FFF;
    u += rounding_bias;
    return (uint16_t)(u >> 16);
}

union Bf16x8 {
    uint4 v;
    uint16_t h[8];
};

__global__ void silu_mul_bf16_kernel(const uint16_t* __restrict__ x,
                                     const uint16_t* __restrict__ y,
                                     uint16_t* __restrict__ out,
                                     int64_t n) {
    int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx + 8 <= n) {
        Bf16x8 xv, yv, ov;
        xv.v = *reinterpret_cast<const uint4*>(x + idx);
        yv.v = *reinterpret_cast<const uint4*>(y + idx);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float xf = bf16_to_float(xv.h[i]);
            float yf = bf16_to_float(yv.h[i]);
            // torch computes silu as bf16(x * bf16(sigmoid(x))): the sigmoid is
            // rounded to bf16 before the multiply, and the product is rounded
            // again.  Reproducing that order is what makes the result bit-exact
            // against the reference; a single-rounding x/(1+exp(-x)) differs by
            // up to 6 bf16 ULP.
            float sig = 1.0f / (1.0f + expf(-xf));
            float sigr = bf16_to_float(float_to_bf16(sig));
            float s = bf16_to_float(float_to_bf16(xf * sigr));
            ov.h[i] = float_to_bf16(s * yf);
        }
        *reinterpret_cast<uint4*>(out + idx) = ov.v;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int64_t j = idx + i;
            if (j < n) {
                float xf = bf16_to_float(x[j]);
                float yf = bf16_to_float(y[j]);
                float sig = 1.0f / (1.0f + expf(-xf));
                float sigr = bf16_to_float(float_to_bf16(sig));
                float s = bf16_to_float(float_to_bf16(xf * sigr));
                out[j] = float_to_bf16(s * yf);
            }
        }
    }
}

void launch_silu_mul_bf16(const uint16_t* x, const uint16_t* y, uint16_t* out, int64_t n) {
    if (n <= 0) return;
    const int threads = 256;
    const int vec = 8;
    int64_t blocks = (n + threads * vec - 1) / (threads * vec);
    silu_mul_bf16_kernel<<<(unsigned int)blocks, threads>>>(x, y, out, n);
}
