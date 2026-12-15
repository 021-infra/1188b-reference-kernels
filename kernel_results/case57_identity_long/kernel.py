import torch
import torch_musa
import ew35_identity_long_musa as _ext

def kernel_function(x):
    return _ext.identity_long(x)
