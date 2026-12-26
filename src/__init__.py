"""LOTO7 research pipeline.

XGBoost and LightGBM need an OpenMP runtime, which macOS does not include.
PyTorch ships one, so load it here, before either library is imported.
"""
import ctypes
import importlib.util
import sys
from pathlib import Path

if sys.platform == "darwin":
    _spec = importlib.util.find_spec("torch")
    if _spec and _spec.origin:
        _omp = Path(_spec.origin).parent / "lib" / "libomp.dylib"
        if _omp.exists():
            ctypes.CDLL(str(_omp), mode=ctypes.RTLD_GLOBAL)
