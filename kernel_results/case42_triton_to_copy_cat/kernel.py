import torch
import kernel_cast_cat as _ext


def kernel_function(a, b):
    return _ext.fused_cast_cat(a, b)
