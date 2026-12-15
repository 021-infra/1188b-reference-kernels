import silu_mul_musa

def kernel_function(x, y):
    return silu_mul_musa.silu_mul(x, y)
