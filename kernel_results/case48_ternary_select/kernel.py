import torch
import torch_musa
import ew17_ternary_select_ext

def kernel_function(cond, a, b):
    return ew17_ternary_select_ext.select_forward(cond, a, b)
