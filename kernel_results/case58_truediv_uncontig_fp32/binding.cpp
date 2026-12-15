#include <torch/extension.h>
#include <ATen/ATen.h>

void launch_truediv_physical(const float* in, float* out, int64_t n);
void launch_truediv_strided(const float* in, float* out,
                            int64_t rows, int64_t cols,
                            int64_t stride0, int64_t stride1,
                            int64_t out_stride0, int64_t out_stride1);

torch::Tensor truediv_uncontig(torch::Tensor x) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.dim() == 2, "Input must be 2D");

    auto out = at::empty_strided(x.sizes(), x.strides(), x.options());

    if (x.is_non_overlapping_and_dense()) {
        int64_t n = x.numel();
        launch_truediv_physical(x.data_ptr<float>(), out.data_ptr<float>(), n);
    } else {
        int64_t rows = x.size(0);
        int64_t cols = x.size(1);
        int64_t s0 = x.stride(0);
        int64_t s1 = x.stride(1);
        int64_t os0 = out.stride(0);
        int64_t os1 = out.stride(1);
        launch_truediv_strided(x.data_ptr<float>(), out.data_ptr<float>(),
                               rows, cols, s0, s1, os0, os1);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("truediv_uncontig", &truediv_uncontig, "TrueDiv by 2.0 for non-contiguous fp32");
}
