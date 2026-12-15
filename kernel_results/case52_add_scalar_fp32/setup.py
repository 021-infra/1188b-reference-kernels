from setuptools import setup
from torch_musa.utils.musa_extension import MUSAExtension, BuildExtension

setup(
    name="ew30_add_scalar_fp32_ext",
    ext_modules=[MUSAExtension(name="ew30_add_scalar_fp32_ext",
                               sources=["binding.cpp", "kernel.mu"])],
    cmdclass={"build_ext": BuildExtension},
)
