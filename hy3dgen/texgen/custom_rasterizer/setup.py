from setuptools import setup, find_packages
import torch
from torch.utils.cpp_extension import BuildExtension, CppExtension

# build custom rasterizer
# build with `python setup.py install` (or `pip install --no-build-isolation .`)
# Uses CUDAExtension when CUDA is available; falls back to optimized C++ CPU extension on macOS/CPU.

if torch.cuda.is_available():
    from torch.utils.cpp_extension import CUDAExtension
    custom_rasterizer_module = CUDAExtension(
        'custom_rasterizer_kernel',
        [
            'lib/custom_rasterizer_kernel/rasterizer.cpp',
            'lib/custom_rasterizer_kernel/grid_neighbor.cpp',
            'lib/custom_rasterizer_kernel/rasterizer_gpu.cu',
        ],
        define_macros=[('WITH_CUDA', '1')],
    )
else:
    custom_rasterizer_module = CppExtension(
        'custom_rasterizer_kernel',
        [
            'lib/custom_rasterizer_kernel/rasterizer.cpp',
            'lib/custom_rasterizer_kernel/grid_neighbor.cpp',
        ],
        extra_compile_args=['-O3', '-std=c++20'],
    )

setup(
    packages=find_packages(),
    version='0.1',
    name='custom_rasterizer',
    include_package_data=True,
    package_dir={'': '.'},
    ext_modules=[
        custom_rasterizer_module,
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
