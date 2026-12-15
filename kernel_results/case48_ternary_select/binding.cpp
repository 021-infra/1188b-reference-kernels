#include <torch/extension.h>
#include <ATen/ATen.h>

void launch_select(const unsigned char* cond, const float* a, const float* b,
                   float* out, int64_t n);

torch::Tensor select_forward(torch::Tensor cond, torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(cond.scalar_type() == at::kBool, "cond must be bool");
    TORCH_CHECK(a.scalar_type() == at::kFloat, "a must be float32");
    TORCH_CHECK(b.scalar_type() == at::kFloat, "b must be float32");
    TORCH_CHECK(cond.is_contiguous(), "cond must be contiguous");
    TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
    TORCH_CHECK(cond.numel() == a.numel() && b.numel() == a.numel(),
                "all inputs must have the same numel");

    auto out = torch::empty_like(a);
    const unsigned char* cond_ptr =
        reinterpret_cast<const unsigned char*>(cond.data_ptr<bool>());
    launch_select(cond_ptr, a.data_ptr<float>(), b.data_ptr<float>(),
                  out.data_ptr<float>(), a.numel());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("select_forward", &select_forward, "ternary select forward");
}
