#include <torch/extension.h>
#include <ATen/ATen.h>

void launch_swiglu(const void* x, void* y, int64_t rows, int64_t half);

torch::Tensor swiglu_forward(torch::Tensor x) {
    TORCH_CHECK(x.dim() == 2, "x must be 2D");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bf16");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    int64_t rows = x.size(0);
    int64_t total = x.size(1);
    TORCH_CHECK(total % 2 == 0, "last dim must be even");
    int64_t half = total / 2;
    auto y = torch::empty({rows, half}, x.options());
    launch_swiglu(x.data_ptr(), y.data_ptr(), rows, half);
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("swiglu_forward", &swiglu_forward, "SwiGLU forward");
}
