#!/usr/bin/env python3
"""Test trigonometric functions: nk.sin, nk.cos, nk.atan.

Covers: float64, float32.
Baselines: math.sin/cos/atan (C libm double precision), NumPy references.
Matches C++ suite: test/trigonometry.cpp.
Run: python -m pytest test/trigonometry.py

File: test/trigonometry.py
Author: Ash Vardanian
Date: February 27, 2026
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable

import pytest
from base import (
    ALGEBRAIC_DTYPES,
    ALGEBRAIC_NDIMS,
    NUMKONG_ATOL,
    NUMKONG_RTOL,
    SETTINGS,
    assert_allclose,
    collect_errors,
    make_random,
    make_random_buffer,
    numpy_available,
    timed_call,
)

import numkong as nk


if numpy_available:
    import numpy as np


def baseline_sin(a, dtype=None):
    """Reference sin via NumPy."""
    return np.sin(a)


def baseline_cos(a, dtype=None):
    """Reference cos via NumPy."""
    return np.cos(a)


def baseline_atan(a, dtype=None):
    """Reference arctan via NumPy."""
    return np.arctan(a)


def precise_sin(a, dtype=None):
    """High-precision sin via math.sin (C libm double precision)."""
    return [math.sin(float(x)) for x in a]


def precise_cos(a, dtype=None):
    """High-precision cos via math.cos (C libm double precision)."""
    return [math.cos(float(x)) for x in a]


def precise_atan(a, dtype=None):
    """High-precision atan via math.atan (C libm double precision)."""
    return [math.atan(float(x)) for x in a]


KERNELS_TRIGONOMETRY: dict[str, tuple[Callable, Callable, Callable]] = {
    "sin": (baseline_sin, nk.sin, precise_sin),
    "cos": (baseline_cos, nk.cos, precise_cos),
    "atan": (baseline_atan, nk.atan, precise_atan),
}

trigonometry_shapes = [(d,) for d in SETTINGS.dims] + ([(6, 8), (4, 5, 3)] if numpy_available else [])
"""Trig ops are shape-invariant: sweep a couple of NumPy-only rank-N shapes alongside the 1-D
`SETTINGS.dims` so the N-D chunk walker is exercised; comparison flattens for rank-agnosticism.
"""


@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", trigonometry_shapes)
@pytest.mark.parametrize("metric", list(KERNELS_TRIGONOMETRY.keys()))
def test_trigonometry_matches_the_precise_reference(
    stats, capabilities, shape: tuple, dtype: str, metric: str, np_rng: np.random.Generator
):
    """sin, cos, atan on random inputs of any rank against high-precision baselines."""
    baseline_kernel, simd_kernel, precise_kernel = KERNELS_TRIGONOMETRY[metric]

    if numpy_available:
        a = np_rng.uniform(-np.pi, np.pi, shape).astype(dtype)
        accurate_ns, accurate = timed_call(baseline_kernel, a.astype(np.float64))
        expected_ns, expected = timed_call(baseline_kernel, a)
    else:
        a, a_baseline = make_random(shape, dtype, np_rng)
        accurate_ns, accurate = timed_call(precise_kernel, a_baseline)
        expected_ns, expected = 0, None

    result_ns, result = timed_call(simd_kernel, a, capabilities=capabilities)

    # Elementwise op is shape-invariant; flatten so a rank-N result matches the baseline.
    if numpy_available:
        result = np.asarray(result).reshape(-1)
        accurate = np.asarray(accurate).reshape(-1)
        expected = np.asarray(expected).reshape(-1)

    assert_allclose(result, accurate, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)
    collect_errors(
        metric,
        len(accurate),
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
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("metric", list(KERNELS_TRIGONOMETRY.keys()))
def test_trigonometry_threads_never_change_bytes(capabilities, dtype: str, metric: str, np_rng: np.random.Generator):
    """Splitting a scalar, rows short of a register, a strided or reversed array between threads keeps every byte."""
    kernel = KERNELS_TRIGONOMETRY[metric][1]
    values = np_rng.uniform(-1000, 1000, 40_003).astype(dtype)
    rows = values[: 13 * 3077].reshape(3077, 13)
    for a in (values[7:8].reshape(()), values, values[::-1], rows, rows[::-1], rows[:, ::-1], rows[:, 1:12], rows.T):
        results = [
            np.asarray(kernel(a, stream=nk.Stream.cpu(threads), capabilities=capabilities)).tobytes()
            for threads in (1, 2, 7, 64)
        ]
        assert results.count(results[0]) == len(results), (a.shape, a.strides)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("metric", list(KERNELS_TRIGONOMETRY.keys()))
def test_trigonometry_lanes_ignore_their_neighbors(capabilities, metric: str):
    """Every float16 angle within ±256 keeps its bytes when large angles share its register."""
    kernel = KERNELS_TRIGONOMETRY[metric][1]
    every = np.arange(2**16, dtype=np.uint16).view(np.float16)
    small = every[np.abs(every) <= 256]
    mixed = np.stack([small, np.full_like(small, 1000)], axis=1).ravel()
    alone = np.asarray(kernel(small, capabilities=capabilities))
    crowded = np.asarray(kernel(mixed, capabilities=capabilities))[::2]
    assert alone.tobytes() == crowded.tobytes()


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_trigonometry_holds_at_zero(capabilities, ndim: int, dtype: str):
    """sin(0)~0, cos(0)~1, atan(0)~0."""
    zeros_vector = nk.zeros((ndim,), dtype=dtype)
    sin_values = list(nk.sin(zeros_vector, capabilities=capabilities))
    cos_values = list(nk.cos(zeros_vector, capabilities=capabilities))
    atan_values = list(nk.atan(zeros_vector, capabilities=capabilities))
    for i in range(ndim):
        assert abs(sin_values[i]) < NUMKONG_ATOL, f"sin(0) at {i} = {sin_values[i]}"
        assert abs(cos_values[i] - 1.0) < NUMKONG_ATOL, f"cos(0) at {i} = {cos_values[i]}"
        assert abs(atan_values[i]) < NUMKONG_ATOL, f"atan(0) at {i} = {atan_values[i]}"


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_trigonometry_holds_at_right_angles(capabilities, ndim: int, dtype: str):
    """sin(pi/2)~1, cos(pi/2)~0, atan(1)~pi/4 for all elements."""
    half_pi = nk.full((ndim,), math.pi / 2, dtype=dtype)
    ones_vector = nk.ones((ndim,), dtype=dtype)
    sin_values = list(nk.sin(half_pi, capabilities=capabilities))
    cos_values = list(nk.cos(half_pi, capabilities=capabilities))
    atan_one = list(nk.atan(ones_vector, capabilities=capabilities))
    for i in range(ndim):
        assert abs(sin_values[i] - 1.0) < NUMKONG_ATOL, f"sin(pi/2) at {i} = {sin_values[i]}"
        assert abs(cos_values[i]) < NUMKONG_ATOL, f"cos(pi/2) at {i} = {cos_values[i]}"
        assert abs(atan_one[i] - math.pi / 4) < NUMKONG_ATOL, f"atan(1) at {i} = {atan_one[i]}"


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_sine_and_cosine_obey_the_pythagorean_identity(capabilities, ndim: int, dtype: str, rng: random.Random):
    """sin^2(x) + cos^2(x) ~ 1."""
    input_angles = make_random_buffer(rng, ndim, dtype)
    sin_values = list(nk.sin(input_angles, capabilities=capabilities))
    cos_values = list(nk.cos(input_angles, capabilities=capabilities))
    for i in range(ndim):
        identity = sin_values[i] ** 2 + cos_values[i] ** 2
        assert abs(identity - 1.0) < NUMKONG_ATOL, f"sin²+cos²={identity} at [{i}]"


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_sine_is_odd_and_cosine_is_even(capabilities, ndim: int, dtype: str):
    """sin(-x) ~ -sin(x) (odd), cos(-x) ~ cos(x) (even)."""
    for random_angles in [0.5, 1.0, 2.0]:
        positive_input = nk.full((ndim,), random_angles, dtype=dtype)
        negative_input = nk.full((ndim,), -random_angles, dtype=dtype)
        sin_positive = list(nk.sin(positive_input, capabilities=capabilities))
        sin_negative = list(nk.sin(negative_input, capabilities=capabilities))
        cos_positive = list(nk.cos(positive_input, capabilities=capabilities))
        cos_negative = list(nk.cos(negative_input, capabilities=capabilities))
        for i in range(ndim):
            assert abs(sin_negative[i] + sin_positive[i]) < NUMKONG_ATOL, (
                f"sin(-{random_angles}) + sin({random_angles}) = {sin_negative[i] + sin_positive[i]}"
            )
            assert abs(cos_negative[i] - cos_positive[i]) < NUMKONG_ATOL, (
                f"cos(-{random_angles}) - cos({random_angles}) = {cos_negative[i] - cos_positive[i]}"
            )
