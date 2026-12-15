import torch
import ew34_identity_u8_ext


def kernel_function(x):
    return ew34_identity_u8_ext.identity_u8(x)
