import ew30_add_scalar_fp32_ext


def kernel_function(x):
    return ew30_add_scalar_fp32_ext.add_scalar_forward(x)
