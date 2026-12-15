from setuptools import setup
from torch_musa.utils.musa_extension import MUSAExtension, BuildExtension

setup(
    name="ew35_identity_long_musa",
    ext_modules=[MUSAExtension(name="ew35_identity_long_musa",
                               sources=["binding.cpp", "kernel.mu"])],
    cmdclass={"build_ext": BuildExtension},
)
