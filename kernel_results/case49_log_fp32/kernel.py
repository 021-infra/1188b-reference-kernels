import torch
import torch_musa
import ew20_log_fp32_ext

def kernel_function(x):
    return ew20_log_fp32_ext.log_forward(x)
