#include <musa_runtime.h>
#include <stdint.h>

__global__ void identity_long_kernel(const int64_t* __restrict__ in, int64_t* __restrict__ out, int64_t n) {
    int64_t base = (int64_t)(blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (base + 7 < n) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[base + i] = in[base + i];
    } else {
        for (int i = 0; i < 8; ++i) {
            int64_t idx = base + i;
            if (idx < n) out[idx] = in[idx];
        }
    }
}

void launch_identity_long(const int64_t* in, int64_t* out, int64_t n) {
    if (n <= 0) return;
    const int threads = 128;
    const int vec = 8;
    int blocks = (int)((n + threads * vec - 1) / (threads * vec));
    identity_long_kernel<<<blocks, threads>>>(in, out, n);
}
