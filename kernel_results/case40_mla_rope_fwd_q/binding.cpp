#include <torch/extension.h>
#include <ATen/ATen.h>
#include <cstdint>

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
    int64_t stride_s3
);

torch::Tensor rotary_q(torch::Tensor q, torch::Tensor cos, torch::Tensor sin) {
    TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q must be bf16");
    TORCH_CHECK(cos.scalar_type() == at::kFloat, "cos must be float");
    TORCH_CHECK(sin.scalar_type() == at::kFloat, "sin must be float");
    TORCH_CHECK(q.dim() == 4, "q must be 4D");
    int seq = q.size(0);
    int nheads = q.size(2);
    launch_rotary_q(
        (uint16_t*)q.data_ptr(),
        (const float*)cos.data_ptr(),
        (const float*)sin.data_ptr(),
        seq, nheads,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        cos.stride(0), cos.stride(1), cos.stride(2), cos.stride(3),
        sin.stride(0), sin.stride(1), sin.stride(2), sin.stride(3)
    );
    return q;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rotary_q", &rotary_q, "rotary_q");
}
