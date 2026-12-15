#include <torch/extension.h>
#include <ATen/ATen.h>

void launch_swiglu_bwd(const void* dout, const void* x, void* out, int64_t rows, int64_t cols);

torch::Tensor swiglu_bwd(torch::Tensor dout, torch::Tensor x) {
    TORCH_CHECK(dout.is_contiguous(), "dout must be contiguous");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(dout.scalar_type() == at::kBFloat16, "dout must be bfloat16");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(dout.dim() == 2, "dout must be 2D");
    TORCH_CHECK(x.dim() == 2, "x must be 2D");
    int64_t rows = dout.size(0);
    int64_t cols = dout.size(1);
    TORCH_CHECK(x.size(0) == rows && x.size(1) == 2 * cols, "x shape mismatch");
    auto out = torch::empty({rows, 2 * cols}, dout.options());
    launch_swiglu_bwd(
        reinterpret_cast<const void*>(dout.data_ptr()),
        reinterpret_cast<const void*>(x.data_ptr()),
        reinterpret_cast<void*>(out.data_ptr()),
        rows, cols);
    return out;
}

PYBIND11_MODULE(swiglu_bwd_ext, m) {
    m.def("swiglu_bwd", &swiglu_bwd, "SwiGLU backward");
}
