import os

# os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6+PTX"
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

if __name__ == '__main__':
    # src_dir = 'D:\Programs\CUDA/NAC2'
    src_dir = './'
    nvcc_args = []
    #nvcc_args = ['-arch=compute_86', '-code=sm_86']  # 3060/3090
    #nvcc_args = ['-arch=compute_89', '-code=sm_89']  # 4090
    # cuda_dir = 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.6/'
    cxx_args = ['-fopenmp']
    sources = []
    for file_name in os.listdir(src_dir):
        if file_name.endswith('cu') or file_name.endswith('cpp'):
            file_pth = os.path.join(src_dir, file_name)
            sources.append(file_pth)

    setup(name='nac2',
          version='0.1',
          ext_modules=[
              CUDAExtension(name='nac2',
                            sources=sources,
                            # library_dirs=[os.path.join(cuda_dir, 'lib', 'x64')],
                            # libraries=['cublas'],
                            extra_compile_args={'cxx': cxx_args, 'nvcc': nvcc_args})
          ],
          cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)})
