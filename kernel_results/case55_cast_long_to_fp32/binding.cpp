#include <torch/extension.h>
#include <ATen/ATen.h>

void launch_cast_long_to_float(const int64_t* in, float* out, int64_t n);

at::Tensor cast_long_to_float(const at::Tensor& x) {
    TORCH_CHECK(x.scalar_type() == at::kLong, "input must be int64");
    TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
    auto out = at::empty(x.sizes(), x.options().dtype(at::kFloat));
    launch_cast_long_to_float(x.data_ptr<int64_t>(), out.data_ptr<float>(), x.numel());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cast_long_to_float", &cast_long_to_float, "int64 -> float32");
}
