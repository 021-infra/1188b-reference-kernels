#include <musa_runtime.h>
#include <stdint.h>

union U16x8 { uint4 v; uint16_t h[8]; };

__device__ __forceinline__ float bf16_to_float(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    union { uint32_t u; float f; } v;
    v.u = u;
    return v.f;
}

__device__ __forceinline__ uint16_t float_to_bf16(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    uint32_t u = v.u;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x00007FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float round_bf16(float f) {
    return bf16_to_float(float_to_bf16(f));
}

__global__ void swiglu_bwd_kernel(const uint16_t* __restrict__ dout,
                                  const uint16_t* __restrict__ x,
                                  uint16_t* __restrict__ out,
                                  int64_t rows, int64_t cols) {
    int64_t row = blockIdx.y;
    if (row >= rows) return;
    int64_t col_base = (int64_t)blockIdx.x * blockDim.x * 8 + (int64_t)threadIdx.x * 8;
    if (col_base >= cols) return;

    const uint16_t* dout_row = dout + row * cols;
    const uint16_t* x_row = x + row * (cols * 2);
    const uint16_t* gate_row = x_row;
    const uint16_t* up_row = x_row + cols;

    uint16_t* out_row = out + row * (cols * 2);
    uint16_t* out_gate = out_row;
    uint16_t* out_up = out_row + cols;

    if ((cols % 8 == 0) && (col_base + 8 <= cols)) {
        U16x8 d, g, u;
        d.v = *reinterpret_cast<const uint4*>(dout_row + col_base);
        g.v = *reinterpret_cast<const uint4*>(gate_row + col_base);
        u.v = *reinterpret_cast<const uint4*>(up_row + col_base);

        U16x8 o1, o2;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float gv = bf16_to_float(g.h[i]);
            float uv = bf16_to_float(u.h[i]);
            float dv = bf16_to_float(d.h[i]);
            float sig_f = 1.0f / (1.0f + expf(-gv));
            float sig = round_bf16(sig_f);
            float tmp1 = round_bf16(1.0f - sig);
            float tmp2 = round_bf16(gv * tmp1);
            float tmp3 = round_bf16(1.0f + tmp2);
            float tmp4 = round_bf16(dv * uv);
            float tmp5 = round_bf16(tmp4 * sig);
            float dgate = round_bf16(tmp5 * tmp3);
            // torch's silu multiplies by the *bf16-rounded* sigmoid, not the
            // fp32 one; using sig_f here costs up to 6 bf16 ULP.
            float silu = round_bf16(gv * sig);
            float dup = round_bf16(dv * silu);
            o1.h[i] = float_to_bf16(dgate);
            o2.h[i] = float_to_bf16(dup);
        }
        *reinterpret_cast<uint4*>(out_gate + col_base) = o1.v;
        *reinterpret_cast<uint4*>(out_up + col_base) = o2.v;
    } else {
        int64_t remaining = cols - col_base;
        for (int64_t i = 0; i < remaining; ++i) {
            int64_t col = col_base + i;
            float gv = bf16_to_float(gate_row[col]);
            float uv = bf16_to_float(up_row[col]);
            float dv = bf16_to_float(dout_row[col]);
            float sig_f = 1.0f / (1.0f + expf(-gv));
            float sig = round_bf16(sig_f);
            float tmp1 = round_bf16(1.0f - sig);
            float tmp2 = round_bf16(gv * tmp1);
            float tmp3 = round_bf16(1.0f + tmp2);
            float tmp4 = round_bf16(dv * uv);
            float tmp5 = round_bf16(tmp4 * sig);
            float dgate = round_bf16(tmp5 * tmp3);
            float silu = round_bf16(gv * sig);
            float dup = round_bf16(dv * silu);
            out_gate[col] = float_to_bf16(dgate);
            out_up[col] = float_to_bf16(dup);
        }
    }
}

void launch_swiglu_bwd(const void* dout, const void* x, void* out, int64_t rows, int64_t cols) {
    const int threads = 256;
    const int vec = 8;
    dim3 block(threads);
    dim3 grid((unsigned int)((cols + threads * vec - 1) / (threads * vec)), (unsigned int)rows);
    swiglu_bwd_kernel<<<grid, block>>>(
        reinterpret_cast<const uint16_t*>(dout),
        reinterpret_cast<const uint16_t*>(x),
        reinterpret_cast<uint16_t*>(out),
        rows, cols);
}
