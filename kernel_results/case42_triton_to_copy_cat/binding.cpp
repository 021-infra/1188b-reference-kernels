#include <torch/extension.h>
#include <ATen/ATen.h>

void launch_cast_cat(const void* a, const void* b, void* out,
                     long long na, long long nb);

torch::Tensor fused_cast_cat(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_musa() && b.is_musa(), "inputs must be MUSA tensors");
    TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16,
                "fused_cast_cat expects bfloat16 inputs");
    auto ac = a.contiguous();
    auto bc = b.contiguous();
    const int64_t na = ac.numel();
    const int64_t nb = bc.numel();
    auto out = torch::empty({na + nb}, ac.options().dtype(at::kFloat));
    if (na + nb > 0) {
        launch_cast_cat(ac.data_ptr(), bc.data_ptr(), out.data_ptr(),
                        static_cast<long long>(na), static_cast<long long>(nb));
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_cast_cat", &fused_cast_cat, "bf16 -> fp32 cast + concat");
}
