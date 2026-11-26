import platform

import pybind11
from setuptools import Extension, setup

extra_compile_args = ["-O3", "-std=c++17", "-Wall", "-Wextra", "-fPIC", "-pthread"]
extra_link_args = ["-pthread", "-ldl"]

# Enable hardware CRC32C intrinsics on x86_64 when supported
machine = platform.machine().lower()
if machine in ("x86_64", "amd64"):
    extra_compile_args.append("-msse4.2")

ext_modules = [
    Extension(
        "prismkv._prismkv_C",
        sources=[
            "csrc/bindings.cpp",
            "csrc/slab_pool.cpp",
            "csrc/uring_nvme.cpp",
            "csrc/crc32c.cpp",
        ],
        include_dirs=[
            "csrc",
            pybind11.get_include(),
        ],
        language="c++",
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    )
]

setup(ext_modules=ext_modules)
