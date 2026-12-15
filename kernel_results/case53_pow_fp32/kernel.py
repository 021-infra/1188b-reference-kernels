import torch
import pow2_musa_ext

def kernel_function(x):
    return pow2_musa_ext.pow2_forward(x)
