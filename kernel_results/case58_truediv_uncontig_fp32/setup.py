from setuptools import setup
from torch_musa.utils.musa_extension import MUSAExtension, BuildExtension

setup(
    name="ew37_truediv_uncontig_fp32",
    ext_modules=[MUSAExtension(name="ew37_truediv_uncontig_fp32",
                               sources=["binding.cpp", "kernel.mu"])],
    cmdclass={"build_ext": BuildExtension},
)
