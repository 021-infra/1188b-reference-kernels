#include <musa_runtime.h>
#include <cstdint>

static __device__ __forceinline__ float bits_to_float(unsigned int u) {
    union { unsigned int u; float f; } c;
    c.u = u;
    return c.f;
}

// 8 bf16 (16B) -> 8 fp32 (2x float4), one group per thread.
__global__ void cast_cat_vec_kernel(const uint4* __restrict__ a,
                                    const uint4* __restrict__ b,
                                    float4* __restrict__ oa,
                                    float4* __restrict__ ob,
                                    long long nva, long long nvb) {
    long long i = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (i < nva) {
        uint4 v = a[i];
        float4 r0, r1;
        r0.x = bits_to_float(v.x << 16);
        r0.y = bits_to_float(v.x & 0xFFFF0000u);
        r0.z = bits_to_float(v.y << 16);
        r0.w = bits_to_float(v.y & 0xFFFF0000u);
        r1.x = bits_to_float(v.z << 16);
        r1.y = bits_to_float(v.z & 0xFFFF0000u);
        r1.z = bits_to_float(v.w << 16);
        r1.w = bits_to_float(v.w & 0xFFFF0000u);
        oa[2 * i] = r0;
        oa[2 * i + 1] = r1;
    }
    if (i < nvb) {
        uint4 v = b[i];
        float4 r0, r1;
        r0.x = bits_to_float(v.x << 16);
        r0.y = bits_to_float(v.x & 0xFFFF0000u);
        r0.z = bits_to_float(v.y << 16);
        r0.w = bits_to_float(v.y & 0xFFFF0000u);
        r1.x = bits_to_float(v.z << 16);
        r1.y = bits_to_float(v.z & 0xFFFF0000u);
        r1.z = bits_to_float(v.w << 16);
        r1.w = bits_to_float(v.w & 0xFFFF0000u);
        ob[2 * i] = r0;
        ob[2 * i + 1] = r1;
    }
}

__global__ void cast_cat_scalar_kernel(const unsigned short* __restrict__ a,
                                       const unsigned short* __restrict__ b,
                                       float* __restrict__ out,
                                       long long na, long long nb) {
    long long i = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (i < na) out[i] = bits_to_float((unsigned int)a[i] << 16);
    if (i < nb) out[na + i] = bits_to_float((unsigned int)b[i] << 16);
}

void launch_cast_cat(const void* a, const void* b, void* out,
                     long long na, long long nb) {
    const bool aligned =
        (((uintptr_t)a & 15u) == 0) && (((uintptr_t)b & 15u) == 0) &&
        (((uintptr_t)out & 15u) == 0) && ((na & 3) == 0);
    if (aligned && (na & 7) == 0 && (nb & 7) == 0 && na > 0 && nb > 0) {
        const long long nva = na >> 3;
        const long long nvb = nb >> 3;
        const long long nv = nva > nvb ? nva : nvb;
        const int threads = 256;
        const unsigned int blocks = (unsigned int)((nv + threads - 1) / threads);
        cast_cat_vec_kernel<<<blocks, threads>>>(
            (const uint4*)a, (const uint4*)b,
            (float4*)out, (float4*)((float*)out + na), nva, nvb);
    } else {
        const long long n = na > nb ? na : nb;
        const int threads = 256;
        const unsigned int blocks = (unsigned int)((n + threads - 1) / threads);
        cast_cat_scalar_kernel<<<blocks, threads>>>(
            (const unsigned short*)a, (const unsigned short*)b,
            (float*)out, na, nb);
    }
}
