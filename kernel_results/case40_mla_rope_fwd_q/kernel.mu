#include <musa_runtime.h>
#include <stdint.h>

#define K_DIM 128
#define EMB 64
#define HEADS_PER_GROUP 4
#define THREADS 128

__device__ inline float bf16_to_float(uint16_t h) {
    union { uint32_t u; float f; } conv;
    conv.u = (uint32_t)h << 16;
    return conv.f;
}

__device__ inline uint16_t float_to_bf16(float f) {
    union { float f; uint32_t u; } conv;
    conv.f = f;
    uint32_t u = conv.u;
    uint32_t lsb = (u >> 16) & 1;
    u += 0x7fff + lsb;
    return (uint16_t)(u >> 16);
}

__global__ void rotary_q_kernel(
    uint16_t* q,
    const float* cos,
    const float* sin,
    int seq_len,
    int nheads,
    int64_t stride_q0,
    int64_t stride_q1,
    int64_t stride_q2,
    int64_t stride_q3,
    int64_t stride_c0,
    int64_t stride_c1,
    int64_t stride_c2,
    int64_t stride_c3,
    int64_t stride_s0,
    int64_t stride_s1,
    int64_t stride_s2,
    int64_t stride_s3)
{
    int seq = blockIdx.x;
    if (seq >= seq_len) return;
    int tid = threadIdx.x;
    __shared__ float sc[64], ss[64];

    if (tid < 64) {
        int d = tid;
        int64_t c_off = (int64_t)seq * stride_c0 + (int64_t)d * stride_c3;
        int64_t s_off = (int64_t)seq * stride_s0 + (int64_t)d * stride_s3;
        sc[d] = cos[c_off];
        ss[d] = sin[s_off];
    }
    __syncthreads();

    int groups = nheads / HEADS_PER_GROUP;
    for (int g = 0; g < groups; ++g) {
        int h_local = tid / 32;
        int j = tid % 32;
        int h = g * HEADS_PER_GROUP + h_local;
        int64_t base_off = (int64_t)seq * stride_q0 + (int64_t)h * stride_q2;
        int64_t x1_off = base_off + (int64_t)(K_DIM + 2*j) * stride_q3;
        int64_t x2_off = base_off + (int64_t)(K_DIM + 2*j + 1) * stride_q3;
        float x1 = bf16_to_float(q[x1_off]);
        float x2 = bf16_to_float(q[x2_off]);
        float c1 = sc[j];
        float s1 = ss[j];
        float c2 = sc[32 + j];
        float s2 = ss[32 + j];
        __syncthreads();
        // Explicit round-to-nearest intrinsics keep the compiler from
        // contracting these into FMAs.  torch evaluates x1*c1 and x2*s1 as two
        // separately rounded fp32 products, so an FMA (which keeps the full
        // product) lands on a different bf16 value for ~0.0006% of elements.
        float left = __fsub_rn(__fmul_rn(x1, c1), __fmul_rn(x2, s1));
        float right = __fadd_rn(__fmul_rn(x2, c2), __fmul_rn(x1, s2));
        int64_t out1_off = base_off + (int64_t)(K_DIM + j) * stride_q3;
        int64_t out2_off = base_off + (int64_t)(K_DIM + 32 + j) * stride_q3;
        q[out1_off] = float_to_bf16(left);
        q[out2_off] = float_to_bf16(right);
    }
}

extern "C" void launch_rotary_q(
    uint16_t* q_ptr,
    const float* cos_ptr,
    const float* sin_ptr,
    int seq_len,
    int nheads,
    int64_t stride_q0,
    int64_t stride_q1,
    int64_t stride_q2,
    int64_t stride_q3,
    int64_t stride_c0,
    int64_t stride_c1,
    int64_t stride_c2,
    int64_t stride_c3,
    int64_t stride_s0,
    int64_t stride_s1,
    int64_t stride_s2,
    int64_t stride_s3)
{
    dim3 grid(seq_len);
    dim3 block(THREADS);
    rotary_q_kernel<<<grid, block>>>(
        q_ptr, cos_ptr, sin_ptr, seq_len, nheads,
        stride_q0, stride_q1, stride_q2, stride_q3,
        stride_c0, stride_c1, stride_c2, stride_c3,
        stride_s0, stride_s1, stride_s2, stride_s3);
}
