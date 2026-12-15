import torch
import exp_musa_ext


def kernel_function(x):
    return exp_musa_ext.exp_forward(x)
