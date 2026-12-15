#include <torch/extension.h>
#include <ATen/ATen.h>
#include <cstdint>

void launch_add_scalar_float(const float* in, float* out, int64_t n);

torch::Tensor add_scalar_forward(torch::Tensor x) {
    TORCH_CHECK(x.scalar_type() == at::kFloat, "add_scalar_forward only supports float32");
    auto x_contig = x.is_contiguous() ? x : x.contiguous();
    auto out = torch::empty_like(x_contig);
    int64_t n = x_contig.numel();
    if (n > 0) {
        launch_add_scalar_float(x_contig.data_ptr<float>(), out.data_ptr<float>(), n);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add_scalar_forward", &add_scalar_forward, "x + 1.0 (MUSA)");
}
