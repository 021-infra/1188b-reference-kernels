#include <torch/extension.h>
#include <ATen/ATen.h>
#include <cstdint>

void launch_identity_u8(const unsigned char* in, unsigned char* out, int64_t n);

torch::Tensor identity_u8(torch::Tensor x) {
    TORCH_CHECK(x.scalar_type() == at::kByte, "identity_u8 expects uint8 tensor");
    TORCH_CHECK(x.is_contiguous(), "identity_u8 expects contiguous input");
    auto out = torch::empty_like(x);
    launch_identity_u8(
        reinterpret_cast<const unsigned char*>(x.data_ptr()),
        reinterpret_cast<unsigned char*>(out.data_ptr()),
        x.numel());
    return out;
}

PYBIND11_MODULE(ew34_identity_u8_ext, m) {
    m.def("identity_u8", &identity_u8, "uint8 identity copy");
}
