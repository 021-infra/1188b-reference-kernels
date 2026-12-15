#include <torch/extension.h>
#include <ATen/ATen.h>
#include <stdint.h>

void launch_identity_long(const int64_t* in, int64_t* out, int64_t n);

torch::Tensor identity_long(torch::Tensor x) {
    TORCH_CHECK(x.scalar_type() == at::kLong, "expected int64 tensor");
    TORCH_CHECK(x.is_contiguous(), "expected contiguous tensor");
    auto out = torch::empty_like(x);
    if (x.numel() == 0) return out;
    launch_identity_long(x.data_ptr<int64_t>(), out.data_ptr<int64_t>(), x.numel());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("identity_long", &identity_long, "int64 identity copy");
}
