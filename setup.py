"""Native extension build for the pip package."""
from __future__ import annotations

import os
import platform

from setuptools import Extension, setup


native = os.environ.get("FASTLAMBERT2_NATIVE") == "1"
if native and platform.system() != "Linux":
    raise RuntimeError("FASTLAMBERT2_NATIVE=1 currently requires x86-64 Linux")

sources = [
    "src/scalar_api.cpp",
    "src/batch_api.cpp" if native else "src/portable_batch_api.cpp",
]
compile_args = ["-O3", "-std=c++17"]
libraries: list[str] = []
if native:
    compile_args.append("-march=native")
    libraries.extend(["mvec", "m"])

setup(
    ext_modules=[
        Extension(
            "fastlambert2._native",
            sources=sources,
            include_dirs=["include"],
            language="c++",
            extra_compile_args=compile_args,
            libraries=libraries,
        )
    ]
)
