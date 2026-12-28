#!/usr/bin/env python3
"""Test sparse operations: nk.sparse_dot, nk.sparse_intersect.

Covers: float32/bfloat16 values with uint32/uint16 indices.
Baselines: manual weighted intersection, NumPy intersect1d.
Matches C++ suite: test/sparse.cpp.
Run: python -m pytest test/sparse.py

File: test/sparse.py
Author: Ash Vardanian
Date: September 1, 2024
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from base import (
    NUMKONG_ATOL,
    NUMKONG_RTOL,
    SETTINGS,
    assert_allclose,
    collect_errors,
    downcast_f32_to_dtype,
    make_nk,
    numpy_available,
    timed_call,
)

import numkong as nk


if numpy_available:
    import numpy as np


def baseline_sparse_intersect(x, y, dtype=None):
    """Count of shared indices in NumPy, the reference for `nk.sparse_intersect`."""
    return len(np.intersect1d(x, y))


def baseline_sparse_dot(a_idx, a_val, b_idx, b_val):
    """Dot product over the indices two sparse vectors share, the reference for `nk.sparse_dot`."""
    common = np.intersect1d(a_idx, b_idx)
    total = 0.0
    for idx in common:
        total += float(a_val[np.searchsorted(a_idx, idx)]) * float(b_val[np.searchsorted(b_idx, idx)])
    return total


KERNELS_SPARSE: dict[str, tuple[Callable, Callable, None]] = {
    "sparse_intersect": (baseline_sparse_intersect, nk.sparse_intersect, None),
    "sparse_dot": (baseline_sparse_dot, nk.sparse_dot, None),
}


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(("index_dtype", "weight_dtype"), [("uint32", "float32"), ("uint16", "bfloat16")])
def test_sparse_dot_matches_the_weighted_intersection(
    stats, capabilities, index_dtype: str, weight_dtype: str, np_rng: np.random.Generator
):
    """Test nk.sparse_dot against manual weighted intersection."""
    baseline_kernel, simd_kernel, _ = KERNELS_SPARSE["sparse_dot"]
    sparse_dim = SETTINGS.sparse_dims[0]
    # Random lengths on both sides, kept above the 64 below which the x86 kernels redirect to serial.
    a_length, b_length = np_rng.integers(64, sparse_dim, size=2)
    a_idx = np.sort(np_rng.choice(sparse_dim, size=a_length, replace=False)).astype(index_dtype)
    b_idx = np.sort(np_rng.choice(sparse_dim, size=b_length, replace=False)).astype(index_dtype)
    a_val, a_f64 = downcast_f32_to_dtype(np_rng.standard_normal(len(a_idx)).astype(np.float32), weight_dtype)
    b_val, b_f64 = downcast_f32_to_dtype(np_rng.standard_normal(len(b_idx)).astype(np.float32), weight_dtype)

    result_ns, result = timed_call(
        simd_kernel, a_idx, make_nk(a_val, weight_dtype), b_idx, make_nk(b_val, weight_dtype), capabilities=capabilities
    )

    accurate_ns, accurate = timed_call(baseline_kernel, a_idx, a_f64, b_idx, b_f64)
    expected_ns, expected = timed_call(
        baseline_kernel, a_idx, a_f64.astype(np.float32), b_idx, b_f64.astype(np.float32)
    )

    assert_allclose(result, accurate, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)
    collect_errors(
        "sparse_dot",
        len(a_idx),
        weight_dtype,
        accurate,
        accurate_ns,
        expected,
        expected_ns,
        result,
        result_ns,
        stats,
        capability=capabilities.name.lower().replace("|", "+"),
    )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("dtype", ["uint64", "uint32", "uint16"])
@pytest.mark.parametrize("first_length_bound", [10, 100, 1000])
@pytest.mark.parametrize("second_length_bound", [10, 100, 1000])
def test_sparse_intersect_matches_numpy_intersect1d(
    capabilities,
    dtype: str,
    first_length_bound: int,
    second_length_bound: int,
    np_rng: np.random.Generator,
):
    """Compares the nk.sparse_intersect() function with numpy.intersect1d."""
    a_length = np_rng.integers(1, first_length_bound)
    b_length = np_rng.integers(1, second_length_bound)
    a = np_rng.integers(first_length_bound * 2, size=a_length, dtype=dtype)
    b = np_rng.integers(second_length_bound * 2, size=b_length, dtype=dtype)

    a = np.unique(a)
    b = np.unique(b)

    baseline_kernel, simd_kernel, _ = KERNELS_SPARSE["sparse_intersect"]
    expected = baseline_kernel(a, b)
    result = simd_kernel(a, b, capabilities=capabilities)

    assert round(float(expected)) == round(float(result)), (
        f"Intersection count mismatch: expected {expected}, got {result}. "
        f"Intersection: {np.intersect1d(a, b)}, a={a}, b={b}"
    )
