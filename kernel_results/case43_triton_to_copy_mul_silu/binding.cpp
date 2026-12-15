#include <torch/extension.h>
#include <ATen/ATen.h>
#include <cstdint>

void launch_silu_mul_bf16(const uint16_t* x, const uint16_t* y, uint16_t* out, int64_t n);

at::Tensor silu_mul(at::Tensor x, at::Tensor y) {
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bf16");
    TORCH_CHECK(y.scalar_type() == at::kBFloat16, "y must be bf16");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(y.is_contiguous(), "y must be contiguous");
    TORCH_CHECK(x.numel() == y.numel(), "x and y must have same numel");
    auto out = at::empty_like(x);
    int64_t n = x.numel();
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const uint16_t* yp = reinterpret_cast<const uint16_t*>(y.data_ptr());
    uint16_t* op = reinterpret_cast<uint16_t*>(out.data_ptr());
    launch_silu_mul_bf16(xp, yp, op, n);
    return out;
}

PYBIND11_MODULE(silu_mul_musa, m) {
    m.def("silu_mul", &silu_mul, "silu(x) * y");
}
