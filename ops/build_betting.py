"""Build the optional simulation extension from the repository root."""
from Cython.Build import cythonize
from setuptools import Extension, setup

setup(
    name="riverlens-betting",
    packages=[],
    ext_modules=cythonize(
        [Extension("src." + name.split(".")[0], ["src/" + name], extra_compile_args=["-O3", "-ffp-contract=off"])
         for name in ("_choices.py", "_betting.pyx")],
        build_dir="build/cython",
        compiler_directives={"language_level": 3},
    ),
)
