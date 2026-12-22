from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class GroupByResult:
    keys: np.ndarray
    sums: np.ndarray
    counts: np.ndarray


class BitExactCPUOracle:
    """
    Bit-exact Group-By reference oracle backed by the compiled C++17 shared library
    (`kernels/cpu_oracle/libcpu_oracle.so`) when available, with a bit-identical
    NumPy reference fallback.
    """

    def __init__(self, lib_path: Optional[str | Path] = None) -> None:
        self._lib = None
        candidate = (
            Path(lib_path)
            if lib_path
            else Path(__file__).resolve().parents[2] / "kernels" / "cpu_oracle" / "libcpu_oracle.so"
        )
        if candidate.exists():
            lib = ctypes.CDLL(str(candidate))
            lib.cpu_oracle_groupby_i64.argtypes = [
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int64,
            ]
            lib.cpu_oracle_groupby_i64.restype = ctypes.c_int64
            self._lib = lib

    @property
    def using_cpp_backend(self) -> bool:
        return self._lib is not None

    def compute(self, keys: np.ndarray, values: np.ndarray) -> GroupByResult:
        keys_i64 = np.ascontiguousarray(keys, dtype=np.int64)
        vals_i64 = np.ascontiguousarray(values, dtype=np.int64)
        n = len(keys_i64)

        if self._lib is not None:
            cap = max(1, n)
            out_k = np.empty(cap, dtype=np.int64)
            out_s = np.empty(cap, dtype=np.int64)
            out_c = np.empty(cap, dtype=np.uint64)
            ng = self._lib.cpu_oracle_groupby_i64(
                keys_i64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                vals_i64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.c_int64(n),
                out_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_int64(cap),
            )
            if ng < 0:
                raise RuntimeError(f"C++ oracle buffer overflow: required {-ng}")
            return GroupByResult(keys=out_k[:ng].copy(), sums=out_s[:ng].copy(), counts=out_c[:ng].copy())

        uniq_k, inv, counts = np.unique(keys_i64, return_inverse=True, return_counts=True)
        sums = np.zeros(len(uniq_k), dtype=np.int64)
        np.add.at(sums, inv, vals_i64)
        return GroupByResult(keys=uniq_k, sums=sums, counts=counts.astype(np.uint64))

    def verify(self, candidate: GroupByResult, reference: GroupByResult) -> bool:
        return (
            np.array_equal(candidate.keys, reference.keys)
            and np.array_equal(candidate.sums, reference.sums)
            and np.array_equal(candidate.counts, reference.counts)
        )
