#include <torch/extension.h>
#include <ATen/ATen.h>
#include <stdint.h>

void launch_exp_fp32(const float* in, float* out, int64_t n);

torch::Tensor exp_forward(torch::Tensor x) {
  TORCH_CHECK(x.scalar_type() == at::kFloat, "exp_forward only supports float32");
  auto xc = x.contiguous();
  auto out = torch::empty_like(xc);
  if (xc.numel() > 0) {
    launch_exp_fp32(xc.data_ptr<float>(), out.data_ptr<float>(), xc.numel());
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("exp_forward", &exp_forward, "fp32 exp forward");
}
