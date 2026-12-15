import torch
import torch_musa
import swiglu_musa_ext

def kernel_function(x):
    return swiglu_musa_ext.swiglu_forward(x)
