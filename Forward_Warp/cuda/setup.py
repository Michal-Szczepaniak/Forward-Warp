from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name="forward_warp_cuda",
    ext_modules=[
        CppExtension(
            "forward_warp_cuda",
            [
                "forward_warp_cuda.cpp",
                "forward_warp_cuda_kernel.cu",
            ],
        ),
    ],
    cmdclass={
        "build_ext": BuildExtension
    },
)
