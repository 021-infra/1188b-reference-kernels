import torch
import rotary_q_ext

def kernel_function(q, cos, sin):
    return rotary_q_ext.rotary_q(q, cos, sin)
