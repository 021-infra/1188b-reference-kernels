#include <musa_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float bf16_to_float(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    union { uint32_t u; float f; } v;
    v.u = u;
    return v.f;
}

__device__ __forceinline__ uint16_t float_to_bf16(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    uint32_t u = v.u;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float swiglu_silu(float g) {
    float sig = 1.0f / (1.0f + expf(-g));
    float sigr = bf16_to_float(float_to_bf16(sig));
    return bf16_to_float(float_to_bf16(g * sigr));
}

__device__ __forceinline__ uint32_t swiglu_word(uint32_t gw, uint32_t uw) {
    uint16_t g0 = (uint16_t)(gw & 0xFFFFu);
    uint16_t g1 = (uint16_t)(gw >> 16);
    uint16_t u0 = (uint16_t)(uw & 0xFFFFu);
    uint16_t u1 = (uint16_t)(uw >> 16);
    float fg0 = bf16_to_float(g0);
    float fg1 = bf16_to_float(g1);
    float fu0 = bf16_to_float(u0);
    float fu1 = bf16_to_float(u1);
    // torch computes silu as bf16(g * bf16(sigmoid(g))); rounding the sigmoid
    // first is required for bit-exactness (a single-rounding g/(1+exp(-g))
    // differs by up to 6 bf16 ULP).
    float o0 = swiglu_silu(fg0) * fu0;
    float o1 = swiglu_silu(fg1) * fu1;
    uint32_t b0 = (uint32_t)float_to_bf16(o0);
    uint32_t b1 = (uint32_t)float_to_bf16(o1);
    return b0 | (b1 << 16);
}

struct alignas(16) Vec4u {
    uint32_t x, y, z, w;
};

// Specialised path for the recorded shape (16384 x 5120 -> 16384 x 2560).
// One block per row, one thread per 8 output elements: the row/column split
// comes from the grid instead of a 64-bit integer division, which is what the
// generic kernel below spends most of its time on.
__global__ void swiglu_2560_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
                                   int rows) {
    constexpr int HALF = 2560;
    int row = blockIdx.x;
    int col_vec = threadIdx.x;
    int64_t gate_offset = (int64_t)row * (HALF * 2) + col_vec * 8;
    int64_t up_offset = gate_offset + HALF;
    int64_t out_offset = (int64_t)row * HALF + col_vec * 8;
    const Vec4u g4 = *reinterpret_cast<const Vec4u*>(x + gate_offset);
    const Vec4u u4 = *reinterpret_cast<const Vec4u*>(x + up_offset);
    Vec4u o4;
    o4.x = swiglu_word(g4.x, u4.x);
    o4.y = swiglu_word(g4.y, u4.y);
    o4.z = swiglu_word(g4.z, u4.z);
    o4.w = swiglu_word(g4.w, u4.w);
    *reinterpret_cast<Vec4u*>(y + out_offset) = o4;
}

__global__ void swiglu_vec_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
                                  int64_t rows, int64_t half) {
    int64_t vec_per_row = half / 8;
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_vec = rows * vec_per_row;
    if (tid >= total_vec) return;
    int64_t row = tid / vec_per_row;
    int64_t col_vec = tid - row * vec_per_row;
    int64_t gate_offset = row * (half * 2) + col_vec * 8;
    int64_t up_offset = gate_offset + half;
    int64_t out_offset = row * half + col_vec * 8;
    const Vec4u g4 = *reinterpret_cast<const Vec4u*>(x + gate_offset);
    const Vec4u u4 = *reinterpret_cast<const Vec4u*>(x + up_offset);
    Vec4u o4;
    o4.x = swiglu_word(g4.x, u4.x);
    o4.y = swiglu_word(g4.y, u4.y);
    o4.z = swiglu_word(g4.z, u4.z);
    o4.w = swiglu_word(g4.w, u4.w);
    *reinterpret_cast<Vec4u*>(y + out_offset) = o4;
}

__global__ void swiglu_scalar_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
                                     int64_t rows, int64_t half) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * half;
    if (idx >= total) return;
    int64_t row = idx / half;
    int64_t col = idx - row * half;
    int64_t gate_offset = row * (half * 2) + col;
    int64_t up_offset = gate_offset + half;
    float g = bf16_to_float(x[gate_offset]);
    float u = bf16_to_float(x[up_offset]);
    float o = swiglu_silu(g) * u;
    y[idx] = float_to_bf16(o);
}

void launch_swiglu(const void* x, void* y, int64_t rows, int64_t half) {
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x);
    uint16_t* y16 = reinterpret_cast<uint16_t*>(y);
    if (rows == 0 || half == 0) return;
    if (half == 2560 && rows <= 2147483647LL) {
        // 2560 / 8 = 320 threads, one block per row: no integer division.
        swiglu_2560_kernel<<<(int)rows, 320>>>(x16, y16, (int)rows);
    } else if (half % 8 == 0) {
        int64_t vec_per_row = half / 8;
        int64_t total_vec = rows * vec_per_row;
        int block = 256;
        int grid = (int)((total_vec + block - 1) / block);
        swiglu_vec_kernel<<<grid, block>>>(x16, y16, rows, half);
    } else {
        int64_t total = rows * half;
        int block = 256;
        int grid = (int)((total + block - 1) / block);
        swiglu_scalar_kernel<<<grid, block>>>(x16, y16, rows, half);
    }
}
