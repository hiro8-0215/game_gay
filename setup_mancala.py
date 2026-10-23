"""Build the isolated native Kalah search backend."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pybind11
from setuptools import Extension, setup


def _prepare_windows_compiler_path():
    if os.name != "nt":
        return
    try:
        from setuptools._distutils._msvccompiler import _get_vc_env

        vc_env = _get_vc_env("x64")
    except Exception:
        return
    candidates = []
    for include_dir in vc_env.get("include", "").split(os.pathsep):
        include_path = Path(include_dir)
        if include_path.name.lower() != "include":
            continue
        compiler_bin = include_path.parent / "bin" / "Hostx64" / "x64"
        if (compiler_bin / "cl.exe").exists():
            candidates.append(str(compiler_bin))
    if candidates:
        os.environ["PATH"] = os.pathsep.join(
            candidates + [os.environ.get("PATH", "")]
        )


_prepare_windows_compiler_path()

SOURCE_PATH = Path(__file__).resolve().parent / "mancala_mcts.cpp"
NATIVE_SOURCE_SHA256 = hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest()

ext_modules = [
    Extension(
        "fast_mancala",
        ["mancala_mcts.cpp"],
        include_dirs=[pybind11.get_include()],
        define_macros=[
            ("MANCALA_MCTS_SOURCE_SHA256", f'"{NATIVE_SOURCE_SHA256}"')
        ],
        language="c++",
        extra_compile_args=(
            ["/O2", "/std:c++17", "/openmp"]
            if os.name == "nt"
            else ["-O3", "-std=c++17", "-fopenmp"]
        ),
        extra_link_args=["/MANIFEST:NO"] if os.name == "nt" else ["-fopenmp"],
    ),
]

setup(name="fast_mancala", ext_modules=ext_modules)
