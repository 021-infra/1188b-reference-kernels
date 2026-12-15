#include <torch/extension.h>
#include <ATen/ATen.h>

void launch_pow2(const float* in, float* out, int64_t n);

torch::Tensor pow2_forward(torch::Tensor x) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "pow2 only supports float32");
    auto xc = x.contiguous();
    auto out = torch::empty_like(xc);
    int64_t n = xc.numel();
    launch_pow2(xc.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pow2_forward", &pow2_forward, "pow2 forward");
}
