#include <torch/extension.h>
#include <ATen/ATen.h>

template <typename scalar_t>
void launch_log(const scalar_t* in, scalar_t* out, int64_t n);

torch::Tensor log_forward(torch::Tensor x) {
    auto xc = x.contiguous();
    auto out = torch::empty_like(xc);
    auto n = xc.numel();
    if (n == 0) {
        return out;
    }
    AT_DISPATCH_FLOATING_TYPES(xc.scalar_type(), "log_forward", [&] {
        launch_log<scalar_t>(xc.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), n);
    });
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("log_forward", &log_forward, "elementwise log forward");
}
