#!/usr/bin/env python3
"""Test spatial distances: nk.euclidean, nk.sqeuclidean, nk.angular.

Covers: float64, float32, float16, bfloat16, e4m3, e5m2, e2m3, e3m2, int8, uint8,
and the six block-scaled formats.
Baselines: high-precision Decimal accumulation, SciPy spatial.distance.
Matches C++ suite: test/spatial.cpp.
Run: python -m pytest test/spatial.py

File: test/spatial.py
Author: Ash Vardanian
Date: February 22, 2024
"""

from __future__ import annotations

import math
import random
import warnings
from collections.abc import Callable

import pytest
from base import (
    ALGEBRAIC_DTYPES,
    ALGEBRAIC_NDIMS,
    NATIVE_COMPUTE_DTYPE,
    NUMKONG_ATOL,
    NUMKONG_RTOL,
    SETTINGS,
    LazyFormat,
    assert_allclose,
    baseline_angular,
    baseline_euclidean,
    baseline_sqeuclidean,
    collect_errors,
    make_random,
    make_random_buffer,
    numpy_available,
    precise_decimal,
    timed_call,
    tolerances_for_dtype,
)

import numkong as nk


if numpy_available:
    import numpy as np


def precise_sqeuclidean(a, b, dtype=None):
    """High-precision squared Euclidean distance via Python Decimal."""
    with precise_decimal(dtype) as (upcast, _sqrt, _ln):
        return float(sum((upcast(x) - upcast(y)) ** 2 for x, y in zip(a, b)))


def precise_euclidean(a, b, dtype=None):
    """High-precision Euclidean distance, the square root of `precise_sqeuclidean`."""
    return math.sqrt(precise_sqeuclidean(a, b, dtype=dtype))


def precise_angular(a, b, dtype=None):
    """High-precision angular/cosine distance via Python Decimal."""
    with precise_decimal(dtype) as (upcast, sqrt, _ln):
        dot_product = upcast(0)
        norm_left_squared = upcast(0)
        norm_right_squared = upcast(0)
        for x, y in zip(a, b):
            left_value = upcast(x)
            right_value = upcast(y)
            dot_product += left_value * right_value
            norm_left_squared += left_value * left_value
            norm_right_squared += right_value * right_value
        denominator = sqrt(norm_left_squared * norm_right_squared)
        if norm_left_squared == 0 and norm_right_squared == 0:
            return 0.0
        if denominator == 0:
            return 1.0
        return float(1 - dot_product / denominator)


KERNELS_SPATIAL: dict[str, tuple[Callable | None, Callable, Callable]] = {
    "euclidean": (baseline_euclidean if numpy_available else None, nk.euclidean, precise_euclidean),
    "sqeuclidean": (baseline_sqeuclidean if numpy_available else None, nk.sqeuclidean, precise_sqeuclidean),
    "angular": (baseline_angular if numpy_available else None, nk.angular, precise_angular),
}


@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(
    "dtype",
    [
        "float64",
        "float32",
        "bfloat16",
        "float16",
        "e5m2",
        "e4m3",
        "e3m2",
        "e2m3",
        "int8",
        "uint8",
    ],
)
@pytest.mark.parametrize("ndim", SETTINGS.dims)
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "angular"])
def test_spatial_distances_match_the_precise_reference(
    stats, capabilities, ndim: int, dtype: str, metric: str, np_rng: np.random.Generator
):
    """Spatial distances across all numeric dtypes against high-precision Decimal baselines."""
    a_raw, a_baseline = make_random((ndim,), dtype, np_rng)
    b_raw, b_baseline = make_random((ndim,), dtype, np_rng)
    atol, rtol = tolerances_for_dtype(dtype)

    baseline_kernel, simd_kernel, precise_kernel = KERNELS_SPATIAL[metric]

    # High-precision baseline
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        accurate_ns, accurate = timed_call(precise_kernel or baseline_kernel, a_baseline, b_baseline, dtype=dtype)

    # Baseline at native precision (for error stats)
    if baseline_kernel is not None:
        native_dt = NATIVE_COMPUTE_DTYPE.get(dtype, np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected_ns, expected = timed_call(
                baseline_kernel, a_baseline.astype(native_dt), b_baseline.astype(native_dt)
            )
    else:
        expected_ns, expected = 0, None

    # SIMD result
    result_ns, result = timed_call(simd_kernel, a_raw, b_raw, dtype, capabilities=capabilities)

    err_msg = LazyFormat(lambda: f"\n{metric}({dtype}, ndim={ndim}):\n  Accurate:  {accurate}\n  Got:       {result}")

    assert_allclose(result, accurate, atol=atol, rtol=rtol, err_msg=err_msg)
    collect_errors(
        metric,
        ndim,
        dtype,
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
@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("ndim", SETTINGS.dims)
def test_angular_survives_zero_vectors(capabilities, ndim: int, dtype: str, np_rng: np.random.Generator):
    """Tests the nk.angular() function with zero vectors, to catch division by zero errors."""
    a = np.zeros(ndim, dtype=dtype)
    b = (np_rng.standard_normal(ndim) + 1).astype(dtype)

    result = nk.angular(a, b, capabilities=capabilities)
    assert_allclose(result, 1, atol=0, rtol=0, err_msg="a zero vector is 1 from a nonzero one")

    result = nk.angular(a, a, capabilities=capabilities)
    assert_allclose(result, 0, atol=0, rtol=0, err_msg="a zero vector is 0 from itself")

    result = nk.angular(b, b, capabilities=capabilities)
    assert abs(result) < NUMKONG_ATOL, f"Expected 0 distance from itself, but got {result}"

    assert np.all(result >= 0), "Negative result for angular distance"


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_spatial_distance_to_itself_is_zero(capabilities, ndim: int, dtype: str):
    """d(v, v) should be 0 for euclidean, sqeuclidean, and angular."""
    v = nk.full((ndim,), 1.5, dtype=dtype)
    atol = NUMKONG_ATOL
    assert abs(nk.euclidean(v, v, capabilities=capabilities)) < atol
    assert abs(nk.sqeuclidean(v, v, capabilities=capabilities)) < atol
    assert abs(nk.angular(v, v, capabilities=capabilities)) < atol


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_euclidean_from_ones_to_zeros_is_the_root_of_the_dimension(capabilities, ndim: int, dtype: str):
    """euclidean(ones, zeros) = sqrt(n)."""
    ones_vector = nk.ones((ndim,), dtype=dtype)
    zeros_vector = nk.zeros((ndim,), dtype=dtype)
    result = nk.euclidean(ones_vector, zeros_vector, capabilities=capabilities)
    expected = math.sqrt(ndim)
    assert abs(result - expected) < NUMKONG_ATOL + NUMKONG_RTOL * expected


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_sqeuclidean_from_ones_to_zeros_is_the_dimension(capabilities, ndim: int, dtype: str):
    """sqeuclidean(ones, zeros) = n."""
    ones_vector = nk.ones((ndim,), dtype=dtype)
    zeros_vector = nk.zeros((ndim,), dtype=dtype)
    result = nk.sqeuclidean(ones_vector, zeros_vector, capabilities=capabilities)
    assert abs(result - ndim) < NUMKONG_ATOL + NUMKONG_RTOL * ndim


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_spatial_distances_are_symmetric(capabilities, ndim: int, dtype: str, rng: random.Random):
    """Commutativity: d(a, b) = d(b, a) for all spatial metrics."""
    a = make_random_buffer(rng, ndim, dtype)
    b = make_random_buffer(rng, ndim, dtype)
    for metric_fn in [nk.euclidean, nk.sqeuclidean, nk.angular]:
        d_ab = metric_fn(a, b, capabilities=capabilities)
        d_ba = metric_fn(b, a, capabilities=capabilities)
        assert abs(d_ab - d_ba) < NUMKONG_ATOL, f"{metric_fn.__name__}: d(a,b)={d_ab} != d(b,a)={d_ba}"


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_spatial_distances_are_non_negative(capabilities, ndim: int, dtype: str, rng: random.Random):
    """Non-negativity: d(a, b) >= 0 for all spatial metrics."""
    a = make_random_buffer(rng, ndim, dtype)
    b = make_random_buffer(rng, ndim, dtype)
    for metric_fn in [nk.euclidean, nk.sqeuclidean, nk.angular]:
        distance = metric_fn(a, b, capabilities=capabilities)
        assert distance >= -NUMKONG_ATOL, f"{metric_fn.__name__}: d(a,b)={distance} is negative"


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_euclidean_obeys_the_triangle_inequality(capabilities, ndim: int, dtype: str, rng: random.Random):
    """Triangle inequality: euclidean(a, c) <= euclidean(a, b) + euclidean(b, c)."""
    a = make_random_buffer(rng, ndim, dtype)
    b = make_random_buffer(rng, ndim, dtype)
    c = make_random_buffer(rng, ndim, dtype)
    d_ac = nk.euclidean(a, c, capabilities=capabilities)
    d_ab = nk.euclidean(a, b, capabilities=capabilities)
    d_bc = nk.euclidean(b, c, capabilities=capabilities)
    assert d_ac <= d_ab + d_bc + NUMKONG_ATOL, (
        f"Triangle inequality violated: d(a,c)={d_ac} > d(a,b)+d(b,c)={d_ab + d_bc}"
    )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float32", "mxfp8e4m3", "nvfp4"])
@pytest.mark.parametrize("broadcast", [False, True])
def test_row_distance_threads_never_change_bytes(dtype: str, broadcast: bool, np_rng: np.random.Generator):
    """Rows split between threads, each holding its own block scales, land the bytes one thread does."""
    rows, columns = 1000, 256
    scales = np.exp2(np_rng.integers(-6, 6, (rows, 1))).astype(np.float32)
    a = nk.Tensor(np_rng.standard_normal((rows, columns), dtype=np.float32) * scales)
    b = nk.Tensor(np_rng.standard_normal((1 if broadcast else rows, columns), dtype=np.float32))
    if dtype != "float32":
        a, b = a.cast(dtype), b.cast(dtype)
    for metric in (nk.angular, nk.sqeuclidean, nk.dot):
        results = [np.asarray(metric(a, b, stream=nk.Stream.cpu(threads))).tobytes() for threads in (1, 2, 7, 64)]
        assert results.count(results[0]) == len(results)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_row_distances_over_their_input_match_one_thread(np_rng: np.random.Generator):
    """An `out` packed into the rows it is computed from is written in order, on any stream."""
    storage = np_rng.random((1000, 256), dtype=np.float32)
    results = []
    for threads in (1, 2, 7, 64):
        rows = storage.copy()
        nk.sqeuclidean(rows, storage[0], out=rows.reshape(-1)[:1000], stream=nk.Stream.cpu(threads))
        results.append(rows.tobytes())
    assert results.count(results[0]) == len(results)


@pytest.mark.parametrize(("distances", "shape"), [(nk.euclidean, (3,)), (nk.cdist, (3, 3))])
def test_distances_refuse_read_only_outputs(distances, shape):
    """Distances never overwrite a `bytes` object."""
    zeros, ones = nk.zeros((3, 8), dtype="f32"), nk.ones((3, 8), dtype="f32")
    storage = bytes(8 * math.prod(shape))
    with pytest.raises(BufferError, match="writable"):
        distances(zeros, ones, out=memoryview(storage).cast("d", shape))
    assert not any(storage)


@pytest.mark.parametrize("dtype", ["nvfp4", "mxfp4", "mxfp6e2m3", "mxfp6e3m2", "mxfp8e4m3", "mxfp8e5m2"])
def test_block_scaled_ones_and_twos_differ_only_in_scale(capabilities, dtype: str):
    """Block-scaled vectors pass their code and scale planes, so ones and twos are a scale apart."""
    ones = nk.full((64,), 1.0, dtype="f32").cast(dtype)
    twos = nk.full((64,), 2.0, dtype="f32").cast(dtype)
    assert nk.dot(ones, twos, capabilities=capabilities) == 128
    assert nk.sqeuclidean(ones, twos, capabilities=capabilities) == 64
    assert abs(nk.euclidean(ones, twos, capabilities=capabilities) - 8) < NUMKONG_ATOL + NUMKONG_RTOL * 8
    assert abs(nk.angular(ones, twos, capabilities=capabilities)) < NUMKONG_ATOL
    assert nk.sqeuclidean(ones[32:], twos[:32], capabilities=capabilities) == 32
    ones_rows, twos_rows = (nk.full((2, 64), value, dtype="f32").cast(dtype) for value in (1.0, 2.0))
    distances = nk.zeros((2,), dtype="f32")
    assert nk.sqeuclidean(ones_rows, twos_rows, out=distances, capabilities=capabilities) is None
    assert (distances[0], distances[1]) == (64, 64)
    broadcast = nk.sqeuclidean(ones_rows, twos_rows[1], out_dtype="f32", capabilities=capabilities)
    assert (broadcast[0], broadcast[1]) == (64, 64)
    with pytest.raises(TypeError, match="reinterpret"):
        nk.sqeuclidean(ones, twos, dtype="u8", capabilities=capabilities)
