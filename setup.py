from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

setup(

    ext_modules=[
        Pybind11Extension("bpe_tokenizer", ["BPE_Tokenizer.cpp"], cxx_std=17),
        Pybind11Extension("deduplication", ["Deduplication.cpp"], cxx_std=17),
    ]
)