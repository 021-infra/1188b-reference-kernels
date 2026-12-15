#include <torch/extension.h>
#include <ATen/ATen.h>

void launch_mul_scalar_fp32(const float* in, float* out, int64_t n);

torch::Tensor mul_scalar_forward(torch::Tensor x) {
    TORCH_CHECK(x.scalar_type() == at::ScalarType::Float, "only float32 is supported");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    auto out = torch::empty_like(x);
    int64_t n = x.numel();
    if (n == 0) {
        return out;
    }
    launch_mul_scalar_fp32(x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mul_scalar_forward", &mul_scalar_forward, "x * 2.0 (fp32)");
}
