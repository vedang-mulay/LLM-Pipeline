from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

setup(
    name="llm_cpp",
    ext_modules=[
        Pybind11Extension("bpe_tokenizer", ["BPE_Tokenizer.cpp"], cxx_std=17),
        Pybind11Extension("deduplication", ["Deduplication.cpp"], cxx_std=17),
    ],
    cmdclass={"build_ext": build_ext},
    py_modules=[],
)