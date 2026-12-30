"""Cython 커널 4개를 빌드한다. 나머지 설정은 pyproject.toml에 있다."""

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup


# Python 기준 구현과 같은 값이 나오도록 부동소수점 재배열과 FMA 결합을 막는다.
COMPILE_ARGS = [
    "-O3",
    "-fno-fast-math",
    "-ffp-contract=off",
    "-fexcess-precision=standard",
]


def kernel(name: str, **options) -> Extension:
    return Extension(
        f"ogc_nexus.native.{name}",
        [f"src/ogc_nexus/native/{name}.pyx"],
        extra_compile_args=COMPILE_ARGS,
        **options,
    )


setup(
    ext_modules=cythonize(
        [
            kernel("anchor", language="c++"),
            kernel("rank"),
            kernel("collision", include_dirs=[numpy.get_include()]),
            kernel("triangle_area", include_dirs=[numpy.get_include()]),
        ],
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
        },
    ),
)
