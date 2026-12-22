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
    mins: Optional[np.ndarray] = None
    maxs: Optional[np.ndarray] = None


@dataclass(frozen=True)
class VerificationReport:
    exact_match: bool
    num_groups_expected: int
    num_groups_actual: int
    first_mismatch_detail: str = ""


class BitExactCPUOracle:
    """
    Bit-exact Group-By reference oracle backed by the compiled C++17 shared library
    (`kernels/cpu_oracle/libcpu_oracle.so`) when available, with a bit-identical
    NumPy fallback. Supports int64 SUM/COUNT/MIN/MAX and Neumaier-compensated float64 SUM.
    """

    def __init__(self, lib_path: Optional[str | Path] = None) -> None:
        self._lib = None
        candidate = (
            Path(lib_path)
            if lib_path
            else Path(__file__).resolve().parents[2]
            / "kernels"
            / "cpu_oracle"
            / "libcpu_oracle.so"
        )
        if candidate.exists():
            lib = ctypes.CDLL(str(candidate))
            lib.cpu_oracle_groupby_full_i64.argtypes = [
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int64,
            ]
            lib.cpu_oracle_groupby_full_i64.restype = ctypes.c_int64

            lib.cpu_oracle_groupby_f64_neumaier.argtypes = [
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int64,
            ]
            lib.cpu_oracle_groupby_f64_neumaier.restype = ctypes.c_int64
            self._lib = lib

    @property
    def using_cpp_backend(self) -> bool:
        return self._lib is not None

    def compute(
        self, keys: np.ndarray, values: np.ndarray, include_minmax: bool = True
    ) -> GroupByResult:
        keys_i64 = np.ascontiguousarray(keys, dtype=np.int64)
        vals_i64 = np.ascontiguousarray(values, dtype=np.int64)
        n = len(keys_i64)

        if self._lib is not None:
            cap = max(1, n)
            out_k = np.empty(cap, dtype=np.int64)
            out_s = np.empty(cap, dtype=np.int64)
            out_mn = np.empty(cap, dtype=np.int64)
            out_mx = np.empty(cap, dtype=np.int64)
            out_c = np.empty(cap, dtype=np.uint64)
            ng = self._lib.cpu_oracle_groupby_full_i64(
                keys_i64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                vals_i64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.c_int64(n),
                out_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_mn.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_mx.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_int64(cap),
            )
            if ng < 0:
                raise RuntimeError(f"C++ oracle buffer overflow: required {-ng}")
            return GroupByResult(
                keys=out_k[:ng].copy(),
                sums=out_s[:ng].copy(),
                counts=out_c[:ng].copy(),
                mins=out_mn[:ng].copy() if include_minmax else None,
                maxs=out_mx[:ng].copy() if include_minmax else None,
            )

        uniq_k, inv, counts = np.unique(keys_i64, return_inverse=True, return_counts=True)
        sums = np.zeros(len(uniq_k), dtype=np.int64)
        np.add.at(sums, inv, vals_i64)

        mins = maxs = None
        if include_minmax:
            mins = np.full(len(uniq_k), np.iinfo(np.int64).max, dtype=np.int64)
            maxs = np.full(len(uniq_k), np.iinfo(np.int64).min, dtype=np.int64)
            np.minimum.at(mins, inv, vals_i64)
            np.maximum.at(maxs, inv, vals_i64)

        return GroupByResult(
            keys=uniq_k, sums=sums, counts=counts.astype(np.uint64), mins=mins, maxs=maxs
        )

    def compute_float64_compensated(
        self, keys: np.ndarray, values: np.ndarray
    ) -> GroupByResult:
        keys_i64 = np.ascontiguousarray(keys, dtype=np.int64)
        vals_f64 = np.ascontiguousarray(values, dtype=np.float64)
        n = len(keys_i64)

        if self._lib is not None:
            cap = max(1, n)
            out_k = np.empty(cap, dtype=np.int64)
            out_s = np.empty(cap, dtype=np.float64)
            out_c = np.empty(cap, dtype=np.uint64)
            ng = self._lib.cpu_oracle_groupby_f64_neumaier(
                keys_i64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                vals_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int64(n),
                out_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_int64(cap),
            )
            if ng < 0:
                raise RuntimeError(f"C++ float64 oracle overflow: required {-ng}")
            return GroupByResult(keys=out_k[:ng].copy(), sums=out_s[:ng].copy(), counts=out_c[:ng].copy())

        uniq_k, inv, counts = np.unique(keys_i64, return_inverse=True, return_counts=True)
        sums = np.zeros(len(uniq_k), dtype=np.float64)
        np.add.at(sums, inv, vals_f64)
        return GroupByResult(keys=uniq_k, sums=sums, counts=counts.astype(np.uint64))

    def verify(self, candidate: GroupByResult, reference: GroupByResult) -> VerificationReport:
        if len(candidate.keys) != len(reference.keys):
            return VerificationReport(
                exact_match=False,
                num_groups_expected=len(reference.keys),
                num_groups_actual=len(candidate.keys),
                first_mismatch_detail=(
                    f"Group count mismatch: expected {len(reference.keys)}, got {len(candidate.keys)}"
                ),
            )
        if not np.array_equal(candidate.keys, reference.keys):
            idx = int(np.argmax(candidate.keys != reference.keys))
            return VerificationReport(
                exact_match=False,
                num_groups_expected=len(reference.keys),
                num_groups_actual=len(candidate.keys),
                first_mismatch_detail=f"Key mismatch at slot {idx}: {candidate.keys[idx]} != {reference.keys[idx]}",
            )
        if not np.array_equal(candidate.sums, reference.sums):
            idx = int(np.argmax(candidate.sums != reference.sums))
            return VerificationReport(
                exact_match=False,
                num_groups_expected=len(reference.keys),
                num_groups_actual=len(candidate.keys),
                first_mismatch_detail=f"Sum mismatch for key={reference.keys[idx]}: {candidate.sums[idx]} != {reference.sums[idx]}",
            )
        if not np.array_equal(candidate.counts, reference.counts):
            idx = int(np.argmax(candidate.counts != reference.counts))
            return VerificationReport(
                exact_match=False,
                num_groups_expected=len(reference.keys),
                num_groups_actual=len(candidate.keys),
                first_mismatch_detail=f"Count mismatch for key={reference.keys[idx]}: {candidate.counts[idx]} != {reference.counts[idx]}",
            )
        if reference.mins is not None and candidate.mins is not None and not np.array_equal(candidate.mins, reference.mins):
            idx = int(np.argmax(candidate.mins != reference.mins))
            return VerificationReport(
                exact_match=False,
                num_groups_expected=len(reference.keys),
                num_groups_actual=len(candidate.keys),
                first_mismatch_detail=f"Min mismatch for key={reference.keys[idx]}",
            )
        if reference.maxs is not None and candidate.maxs is not None and not np.array_equal(candidate.maxs, reference.maxs):
            idx = int(np.argmax(candidate.maxs != reference.maxs))
            return VerificationReport(
                exact_match=False,
                num_groups_expected=len(reference.keys),
                num_groups_actual=len(candidate.keys),
                first_mismatch_detail=f"Max mismatch for key={reference.keys[idx]}",
            )
        return VerificationReport(
            exact_match=True,
            num_groups_expected=len(reference.keys),
            num_groups_actual=len(candidate.keys),
        )
