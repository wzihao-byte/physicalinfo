# Builds mmNorm's ray_tracing CUDA extension in place (same sources/name as mmNorm setup.py), skipping its pip/make steps.
import os, sys
os.chdir(r'D:\rf_repro\code\mmNorm')
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
sys.argv = [sys.argv[0], 'build_ext', '--inplace']
setup(name='ray_tracing',
      ext_modules=[CUDAExtension('ray_tracing', ['src/data_processing/cpp/ray_tracing.cpp',
                                                 'src/data_processing/cuda/ray_tracing_kernel.cu'])],
      cmdclass={'build_ext': BuildExtension})
