import torch
import swiglu_bwd_ext

def kernel_function(dout, x):
    return swiglu_bwd_ext.swiglu_bwd(dout, x)
