#!/usr/bin/env python3
"""Test elementwise operations: nk.scale, nk.add, nk.blend, nk.fma, nk.multiply.

Covers: float64, float32, float16, int8, uint8.
Baselines: high-precision Decimal per-element, NumPy at native precision.
Matches C++ suite: test/each.cpp.
Run: python -m pytest test/each.py

File: test/each.py
Author: Ash Vardanian
Date: October 26, 2024
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import pytest
from base import (
    ALGEBRAIC_DTYPES,
    ALGEBRAIC_NDIMS,
    GPU,
    NUMKONG_ATOL,
    NUMKONG_RTOL,
    SETTINGS,
    assert_allclose,
    collect_errors,
    collect_warnings,
    make_nk,
    make_random,
    numpy_available,
    precise_decimal,
    requires_cuda_or_rocm,
    requires_gpu,
    timed_call,
    tolerances_for_dtype,
)

import numkong as nk


if numpy_available:
    import numpy as np


def normalize_elementwise(r, dtype_new):
    """Clips higher-resolution results to the smaller target dtype without overflow."""
    if np.issubdtype(dtype_new, np.integer):
        dtype_new_info = np.iinfo(dtype_new)
        r = np.nan_to_num(r, nan=0.0, posinf=dtype_new_info.max, neginf=dtype_new_info.min)
        r = np.clip(r, dtype_new_info.min, dtype_new_info.max, out=r)
        r = np.rint(r)
    return r.astype(dtype_new)


elementwise_shapes = [(d,) for d in SETTINGS.dims] + ([(6, 8), (4, 5, 3)] if numpy_available else [])
"""Elementwise ops are shape-invariant: sweep a couple of rank-N shapes (NumPy-only — the Decimal
baseline and the flattening below need it) alongside the 1-D `SETTINGS.dims`, so the N-D chunk
walkers are exercised. The baselines run on the flattened data; the SIMD op runs on the real
rank-N tensor and its result is flattened for comparison.
"""


def flatten_for_baseline(x):
    """Flatten to 1-D for per-element baseline comparison; passthrough without NumPy (1-D only)."""
    return np.asarray(x).reshape(-1) if numpy_available else x


def get_computation_dtypes(x, y):
    """Returns the widened dtype a baseline computes in and the promoted dtype it rounds back to."""
    x = np.asarray(x)
    y = np.asarray(y)
    larger_dtype = np.promote_types(x.dtype, y.dtype)
    if larger_dtype == np.uint8:
        return np.uint16, larger_dtype
    elif larger_dtype == np.int8:
        return np.int16, larger_dtype
    if larger_dtype == np.uint16:
        return np.uint32, larger_dtype
    elif larger_dtype == np.int16:
        return np.int32, larger_dtype
    if larger_dtype == np.uint32:
        return np.uint64, larger_dtype
    elif larger_dtype == np.int32:
        return np.int64, larger_dtype
    else:
        return larger_dtype, larger_dtype


def baseline_scale(x, alpha, beta):
    """Scale operation: alpha * x + beta"""
    compute_dtype, _ = get_computation_dtypes(x, alpha)
    result = alpha * x.astype(compute_dtype) + beta
    return normalize_elementwise(result, x.dtype)


def baseline_blend(x, y, alpha, beta):
    """Weighted sum: alpha * x + beta * y"""
    compute_dtype, _ = get_computation_dtypes(x, y)
    result = x.astype(compute_dtype) * alpha + y.astype(compute_dtype) * beta
    return normalize_elementwise(result, x.dtype)


def baseline_fma(x, y, z, alpha, beta):
    """Fused multiply-add: alpha * x * y + beta * z"""
    compute_dtype, _ = get_computation_dtypes(x, y)
    result = x.astype(compute_dtype) * y.astype(compute_dtype) * alpha + z.astype(compute_dtype) * beta
    return normalize_elementwise(result, x.dtype)


def baseline_add(x, y, out=None):
    """Element-wise sum in a widened dtype, the reference for `nk.add`."""
    compute_dtype, final_dtype = get_computation_dtypes(x, y)
    a = x.astype(compute_dtype) if isinstance(x, np.ndarray) else x
    b = y.astype(compute_dtype) if isinstance(y, np.ndarray) else y
    result = np.add(a, b, out=out, casting="unsafe")
    result = normalize_elementwise(result, final_dtype)
    return result


def baseline_multiply(x, y, out=None):
    """Element-wise product in a widened dtype, the reference for `nk.multiply`."""
    compute_dtype, final_dtype = get_computation_dtypes(x, y)
    a = x.astype(compute_dtype) if isinstance(x, np.ndarray) else x
    b = y.astype(compute_dtype) if isinstance(y, np.ndarray) else y
    result = np.multiply(a, b, out=out, casting="unsafe")
    result = normalize_elementwise(result, final_dtype)
    return result


def baseline_swiglu(gate, up, gate_scale, output_scale):
    """NumPy float64 reference for SwiGLU / SiLU over the rounded inputs."""
    g = np.asarray(gate, dtype=np.float64) * gate_scale
    y = g / (1.0 + np.exp(-g))  # SiLU
    if up is not None:
        y = y * np.asarray(up, dtype=np.float64)
    return y * output_scale


def baseline_rmsnorm(x, gamma, groups, epsilon):
    """NumPy float64 reference for grouped RMSNorm over the rounded input."""
    rows, width = x.shape
    columns = width // groups
    scaled = np.asarray(x, dtype=np.float64).reshape(rows, groups, columns)
    mean_sq = np.mean(scaled * scaled, axis=2, keepdims=True)
    normalized = scaled / np.sqrt(mean_sq + epsilon)
    if gamma is not None:
        normalized = normalized * np.asarray(gamma, dtype=np.float64).reshape(1, 1, columns)
    return normalized.reshape(rows, width)


_INT_CLIP_RANGES = {
    "int32": (-2147483648, 2147483647),
    "int16": (-32768, 32767),
    "int8": (-128, 127),
    "uint32": (0, 4294967295),
    "uint16": (0, 65535),
    "uint8": (0, 255),
}


def _clip_int(values, dtype):
    """Clip and round values to integer dtype range, mirroring normalize_elementwise."""
    clip_range = _INT_CLIP_RANGES.get(dtype)
    if clip_range is None:
        return values
    lo, hi = clip_range
    return [float(max(lo, min(hi, round(v)))) for v in values]


def precise_scale(a, alpha, beta, dtype=None):
    """High-precision scale: α·x + β via Decimal."""
    with precise_decimal(dtype) as (upcast, _sqrt, _ln):
        alpha_value, beta_value = upcast(alpha), upcast(beta)
        result = [float(alpha_value * upcast(x) + beta_value) for x in a]
    return _clip_int(result, dtype) if dtype else result


def precise_add(a, b, dtype=None):
    """High-precision elementwise add via Decimal."""
    with precise_decimal(dtype) as (upcast, _sqrt, _ln):
        result = [float(upcast(x) + upcast(y)) for x, y in zip(a, b)]
    return _clip_int(result, dtype) if dtype else result


def precise_blend(a, b, alpha, beta, dtype=None):
    """High-precision blend: α·x + β·y via Decimal."""
    with precise_decimal(dtype) as (upcast, _sqrt, _ln):
        alpha_value, beta_value = upcast(alpha), upcast(beta)
        result = [float(alpha_value * upcast(x) + beta_value * upcast(y)) for x, y in zip(a, b)]
    return _clip_int(result, dtype) if dtype else result


def precise_fma(a, b, c, alpha, beta, dtype=None):
    """High-precision FMA: α·x·y + β·z via Decimal."""
    with precise_decimal(dtype) as (upcast, _sqrt, _ln):
        alpha_value, beta_value = upcast(alpha), upcast(beta)
        result = [float(alpha_value * upcast(x) * upcast(y) + beta_value * upcast(z)) for x, y, z in zip(a, b, c)]
    return _clip_int(result, dtype) if dtype else result


def precise_multiply(a, b, dtype=None):
    """High-precision elementwise multiply via Decimal."""
    with precise_decimal(dtype) as (upcast, _sqrt, _ln):
        result = [float(upcast(x) * upcast(y)) for x, y in zip(a, b)]
    return _clip_int(result, dtype) if dtype else result


KERNELS_EACH: dict[str, tuple[Callable | None, Callable, Callable]] = {
    "scale": (baseline_scale if numpy_available else None, nk.scale, precise_scale),
    "add": (baseline_add if numpy_available else None, nk.add, precise_add),
    "blend": (baseline_blend if numpy_available else None, nk.blend, precise_blend),
    "fma": (baseline_fma if numpy_available else None, nk.fma, precise_fma),
    "multiply": (baseline_multiply if numpy_available else None, nk.multiply, precise_multiply),
}


def random_coefficients(generator: np.random.Generator, dtype, alpha_div=2, beta_div=2):
    """Draws `alpha` and `beta` scalars, kept small and positive for integer dtypes so results fit."""
    alpha = float(generator.standard_normal())
    beta = float(generator.standard_normal())
    if np.issubdtype(np.dtype(dtype), np.integer):
        alpha, beta = abs(alpha) / alpha_div, abs(beta) / beta_div
    return alpha, beta


@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16", "int8", "uint8"])
@pytest.mark.parametrize("shape", elementwise_shapes)
def test_scale_matches_the_precise_reference(
    stats, capabilities, shape: tuple, dtype: str, np_rng: np.random.Generator
):
    """scale(alpha * x + beta) across float/int dtypes and ranks against a high-precision Decimal baseline."""
    input_raw, input_baseline = make_random(shape, dtype, np_rng)

    alpha, beta = random_coefficients(np_rng, dtype)

    baseline_kernel, simd_kernel, precise_kernel = KERNELS_EACH["scale"]

    # High-precision baseline (per-element Decimal on the flattened data)
    accurate_ns, accurate = timed_call(
        precise_kernel, flatten_for_baseline(input_baseline), alpha=alpha, beta=beta, dtype=dtype
    )

    # Native precision baseline, and the SIMD kernel on the real rank-N tensor
    expected_ns, expected = timed_call(baseline_kernel, flatten_for_baseline(input_raw), alpha=alpha, beta=beta)
    result_ns, result = timed_call(simd_kernel, input_raw, alpha=alpha, beta=beta, capabilities=capabilities)
    result = flatten_for_baseline(result)

    assert_allclose(result, accurate)
    collect_errors(
        "scale",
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

    # out= into a same-shape buffer returns None and matches the allocated result
    out_nk = nk.zeros(shape, dtype=dtype)
    assert simd_kernel(input_raw, alpha=alpha, beta=beta, out=out_nk, capabilities=capabilities) is None
    assert_allclose(flatten_for_baseline(out_nk), result)


@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16", "int8", "uint8"])
@pytest.mark.parametrize("shape", elementwise_shapes)
def test_add_matches_the_precise_reference(stats, capabilities, shape: tuple, dtype: str, np_rng: np.random.Generator):
    """Elementwise addition across float/int dtypes and ranks against a high-precision Decimal baseline."""
    a_raw, a_baseline = make_random(shape, dtype, np_rng)
    b_raw, b_baseline = make_random(shape, dtype, np_rng)

    baseline_kernel, simd_kernel, precise_kernel = KERNELS_EACH["add"]

    # High-precision baseline (per-element Decimal on the flattened data)
    accurate_ns, accurate = timed_call(
        precise_kernel, flatten_for_baseline(a_baseline), flatten_for_baseline(b_baseline), dtype=dtype
    )

    # Native precision baseline, and the SIMD kernel on the real rank-N tensor
    expected_ns, expected = timed_call(baseline_kernel, flatten_for_baseline(a_raw), flatten_for_baseline(b_raw))
    result_ns, result = timed_call(simd_kernel, a_raw, b_raw, capabilities=capabilities)
    result = flatten_for_baseline(result)

    assert_allclose(result, accurate)
    collect_errors(
        "add",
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

    # out= into a same-shape buffer returns None and matches the allocated result
    out_nk = nk.zeros(shape, dtype=dtype)
    assert simd_kernel(a_raw, b_raw, out=out_nk, capabilities=capabilities) is None
    assert_allclose(flatten_for_baseline(out_nk), result)


@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16", "int8", "uint8"])
@pytest.mark.parametrize("shape", elementwise_shapes)
def test_blend_matches_the_precise_reference(
    stats, capabilities, shape: tuple, dtype: str, np_rng: np.random.Generator
):
    """Weighted sum (alpha * x + beta * y) across float/int dtypes and ranks against a Decimal baseline."""
    a_raw, a_baseline = make_random(shape, dtype, np_rng)
    b_raw, b_baseline = make_random(shape, dtype, np_rng)

    alpha, beta = random_coefficients(np_rng, dtype)

    baseline_kernel, simd_kernel, precise_kernel = KERNELS_EACH["blend"]

    # High-precision baseline (per-element Decimal on the flattened data)
    accurate_ns, accurate = timed_call(
        precise_kernel,
        flatten_for_baseline(a_baseline),
        flatten_for_baseline(b_baseline),
        alpha=alpha,
        beta=beta,
        dtype=dtype,
    )

    # Native precision baseline, and the SIMD kernel on the real rank-N tensor
    expected_ns, expected = timed_call(
        baseline_kernel, flatten_for_baseline(a_raw), flatten_for_baseline(b_raw), alpha=alpha, beta=beta
    )
    result_ns, result = timed_call(simd_kernel, a_raw, b_raw, alpha=alpha, beta=beta, capabilities=capabilities)
    result = flatten_for_baseline(result)

    assert_allclose(result, accurate)
    collect_errors(
        "blend",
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

    # out= into a same-shape buffer returns None and matches the allocated result
    out_nk = nk.zeros(shape, dtype=dtype)
    assert simd_kernel(a_raw, b_raw, alpha=alpha, beta=beta, out=out_nk, capabilities=capabilities) is None
    assert_allclose(flatten_for_baseline(out_nk), result)


@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16", "int8", "uint8"])
@pytest.mark.parametrize("shape", elementwise_shapes)
def test_fma_matches_the_precise_reference(stats, capabilities, shape: tuple, dtype: str, np_rng: np.random.Generator):
    """Fused multiply-add (alpha * x * y + beta * z) across float/int dtypes and ranks against a Decimal baseline."""
    a_raw, a_baseline = make_random(shape, dtype, np_rng)
    b_raw, b_baseline = make_random(shape, dtype, np_rng)
    c_raw, c_baseline = make_random(shape, dtype, np_rng)

    alpha, beta = random_coefficients(np_rng, dtype, 512, 3)

    baseline_kernel, simd_kernel, precise_kernel = KERNELS_EACH["fma"]

    # High-precision baseline (per-element Decimal on the flattened data)
    accurate_ns, accurate = timed_call(
        precise_kernel,
        flatten_for_baseline(a_baseline),
        flatten_for_baseline(b_baseline),
        flatten_for_baseline(c_baseline),
        alpha=alpha,
        beta=beta,
        dtype=dtype,
    )

    # Native precision baseline, and the SIMD kernel on the real rank-N tensor
    expected_ns, expected = timed_call(
        baseline_kernel,
        flatten_for_baseline(a_raw),
        flatten_for_baseline(b_raw),
        flatten_for_baseline(c_raw),
        alpha=alpha,
        beta=beta,
    )
    result_ns, result = timed_call(simd_kernel, a_raw, b_raw, c_raw, alpha=alpha, beta=beta, capabilities=capabilities)
    result = flatten_for_baseline(result)

    assert_allclose(result, accurate)
    collect_errors(
        "fma",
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

    # out= into a same-shape buffer returns None and matches the allocated result
    out_nk = nk.zeros(shape, dtype=dtype)
    ret = simd_kernel(a_raw, b_raw, c_raw, alpha=alpha, beta=beta, out=out_nk, capabilities=capabilities)
    assert ret is None
    assert_allclose(flatten_for_baseline(out_nk), result)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    ("first_dtype", "second_dtype"),
    [
        ("float64", "int16"),
        ("float64", "uint8"),
        ("float32", "int8"),
        ("float32", "int32"),
        ("float16", "int8"),
        ("float16", "uint16"),
        ("float32", "float64"),
        ("int16", "uint16"),
    ],
)
@pytest.mark.parametrize("kernel", ["add", "multiply"])
def test_add_and_multiply_promote_mixed_dtypes_like_numpy(first_dtype: str, second_dtype: str, kernel):
    """Mixed-dtype add and multiply promote like `np.result_type`."""
    _, simd_kernel, _ = KERNELS_EACH[kernel]
    a = np.ones(4, dtype=first_dtype)
    b = np.ones(4, dtype=second_dtype)
    assert np.asarray(simd_kernel(a, b)).dtype == np.result_type(a, b)
    assert np.asarray(simd_kernel(b, a)).dtype == np.result_type(a, b)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(
    "dtype",
    [
        ("float64", "float64", "float64"),
        ("float32", "float32", "float32"),
        ("int8", "int8", "int8"),
        ("int16", "int16", "int16"),
        ("int32", "int32", "int32"),
        ("uint8", "uint8", "uint8"),
        ("uint16", "uint16", "uint16"),
        ("uint32", "uint32", "uint32"),
        ("float64", "int16", "uint16"),
        ("float32", "float32", "uint8"),
    ],
)
@pytest.mark.parametrize("kernel", ["add", "multiply"])
def test_add_and_multiply_follow_strides_and_shapes(
    stats, capabilities, dtype: str, kernel, np_rng: np.random.Generator
):
    """Add and multiply on non-contiguous, strided, and shape-mismatched arrays."""
    baseline_kernel, simd_kernel, _ = KERNELS_EACH[kernel]
    first_dtype, second_dtype, output_dtype = dtype
    operator = {"add": "+", "multiply": "*"}[kernel]

    def validate(a, b, inplace_numkong):
        result_numpy = baseline_kernel(a, b)
        result_numkong = np.array(simd_kernel(a, b, capabilities=capabilities))
        assert result_numkong.size == result_numpy.size, (
            f"Result sizes differ: {result_numkong.size} vs {result_numpy.size}"
        )
        assert result_numkong.shape == result_numpy.shape, (
            f"Result shapes differ: {result_numkong.shape} vs {result_numpy.shape}"
        )
        assert result_numkong.dtype == result_numpy.dtype, (
            f"Result dtypes differ: {result_numkong.dtype} vs {result_numpy.dtype} for ({a.dtype} {operator} {b.dtype})"
        )

        if not np.allclose(result_numkong, result_numpy, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL):
            assert_allclose(
                result_numkong,
                result_numpy,
                atol=NUMKONG_ATOL,
                rtol=NUMKONG_RTOL,
                err_msg=f"""
                Result mismatch for ({a.dtype} {operator} {b.dtype})
                First descriptor: {a.__array_interface__}
                Second descriptor: {b.__array_interface__}
                First operand: {a}
                Second operand: {b}
                NumKong result: {result_numkong}
                NumPy result: {result_numpy}
                """,
            )

        inplace_numpy = np.empty_like(inplace_numkong)
        simd_kernel(a, b, out=inplace_numkong, capabilities=capabilities)
        with np.errstate(over="ignore", invalid="ignore"):  # NumPy's unsafe cast into `out` warns on what it wraps
            baseline_kernel(a, b, out=inplace_numpy)

        assert inplace_numkong.size == inplace_numpy.size
        assert inplace_numkong.shape == inplace_numpy.shape
        assert inplace_numkong.dtype == inplace_numpy.dtype

        mismatch_count = np.sum(~np.isclose(inplace_numkong, inplace_numpy, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL))
        if mismatch_count:
            collect_warnings(f"NumPy overflow in ({a.dtype} {operator} {b.dtype} -> {output_dtype})", stats)

        # out= with nk.Tensor buffer; differing dtypes are covered by
        # test_strided_out_of_another_dtype_is_scattered
        if first_dtype == second_dtype == output_dtype and inplace_numkong.ndim == 1:
            out_nk = nk.zeros(inplace_numkong.shape, dtype=output_dtype)
            ret = simd_kernel(a, b, out=out_nk, capabilities=capabilities)
            assert ret is None
            assert_allclose(np.asarray(out_nk), inplace_numkong, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

        return result_numkong

    # Vector-Vector
    a, _ = make_random((6,), first_dtype, np_rng)
    b, _ = make_random((6,), second_dtype, np_rng)
    o = np.zeros(6).astype(output_dtype)
    validate(a, b, o)

    # Larger Vector-Vector
    a, _ = make_random((47,), first_dtype, np_rng)
    b, _ = make_random((47,), second_dtype, np_rng)
    o = np.zeros(47).astype(output_dtype)
    validate(a, b, o)

    # Much larger Vector-Vector
    a, _ = make_random((247,), first_dtype, np_rng)
    b, _ = make_random((247,), second_dtype, np_rng)
    o = np.zeros(247).astype(output_dtype)
    validate(a, b, o)

    # Vector-Scalar
    first_np_dt = np.dtype(first_dtype)
    second_np_dt = np.dtype(second_dtype)
    first_is_unsigned = np.issubdtype(first_np_dt, np.unsignedinteger)
    second_is_unsigned = np.issubdtype(second_np_dt, np.unsignedinteger)
    validate(a, first_np_dt.type(11 if first_is_unsigned else -11), o)
    validate(a, first_np_dt.type(7), o)

    # Scalar-Vector
    validate(second_np_dt.type(13 if second_is_unsigned else -13), b, o)
    validate(second_np_dt.type(5), b, o)

    # Matrix-Matrix
    a, _ = make_random((10, 47), first_dtype, np_rng)
    b, _ = make_random((10, 47), second_dtype, np_rng)
    o = np.zeros((10, 47)).astype(output_dtype)
    validate(a, b, o)

    # Strided Matrix-Matrix
    a_extended, _ = make_random((10, 47), first_dtype, np_rng)
    b_extended, _ = make_random((10, 47), second_dtype, np_rng)
    a = a_extended[::2, 1:]
    b = b_extended[1::2, :-1]
    o = np.zeros((5, 46)).astype(output_dtype)
    validate(a, b, o)

    # Strided Matrix-Matrix with reverse order
    a_extended, _ = make_random((10, 47), first_dtype, np_rng)
    b_extended, _ = make_random((10, 47), second_dtype, np_rng)
    a = a_extended[::-2, 1:]
    b = b_extended[1::2, -2::-1]
    o = np.zeros((5, 46)).astype(output_dtype)
    validate(a, b, o)

    # Shape mismatch errors
    a, _ = make_random((10, 47), first_dtype, np_rng)
    b, _ = make_random((10, 46), second_dtype, np_rng)
    with pytest.raises(ValueError, match="could not be broadcast together"):
        baseline_kernel(a, b)
    with pytest.raises(ValueError, match="shapes don't match"):
        simd_kernel(a, b, capabilities=capabilities)

    a, _ = make_random((6, 2, 3), first_dtype, np_rng)
    b, _ = make_random((6, 6), second_dtype, np_rng)
    with pytest.raises(ValueError, match="could not be broadcast together"):
        baseline_kernel(a, b)
    with pytest.raises(ValueError, match="ranks don't match"):
        simd_kernel(a, b, capabilities=capabilities)

    # Broadcasting not supported
    a, _ = make_random((4, 7, 5, 3), first_dtype, np_rng)
    b, _ = make_random((1, 1, 1, 1), second_dtype, np_rng)
    with pytest.raises(ValueError, match="shapes don't match"):
        simd_kernel(a, b, capabilities=capabilities)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(
    "dtype",
    [
        ("float64", "float64", "float64"),
        ("float32", "float32", "float32"),
        ("float16", "float16", "float16"),
        ("float64", "float64", "float32"),
        ("float32", "float32", "float16"),
    ],
)
@pytest.mark.parametrize("ndim", SETTINGS.dims)
@pytest.mark.parametrize("kernel", ["add", "multiply"])
def test_add_and_multiply_broadcast_scalars(capabilities, ndim: int, dtype: str, kernel, np_rng: np.random.Generator):
    """Add and multiply with scalar-vector and mixed-dtype broadcasting."""
    first_dtype, second_dtype, output_dtype = dtype

    baseline_kernel, simd_kernel, _ = KERNELS_EACH[kernel]

    # Vector-Vector
    a = np_rng.standard_normal(ndim).astype(first_dtype)
    b = np_rng.standard_normal(ndim).astype(second_dtype)
    expected = baseline_kernel(a, b)
    result = np.array(simd_kernel(a, b, capabilities=capabilities))
    assert_allclose(result, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Scalar-Vector
    a = np.dtype(first_dtype).type(np_rng.standard_normal())
    b = np_rng.standard_normal(ndim).astype(second_dtype)
    expected = baseline_kernel(a, b)
    result = np.array(simd_kernel(a, b, capabilities=capabilities))
    assert_allclose(result, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Vector-Scalar
    a = np_rng.standard_normal(ndim).astype(first_dtype)
    b = np.dtype(second_dtype).type(np_rng.standard_normal())
    expected = baseline_kernel(a, b)
    result = np.array(simd_kernel(a, b, capabilities=capabilities))
    assert_allclose(result, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Matrix-Matrix
    a = np_rng.standard_normal((10, ndim // 10 if ndim >= 10 else ndim)).astype(first_dtype)
    b = np_rng.standard_normal((10, ndim // 10 if ndim >= 10 else ndim)).astype(second_dtype)
    expected = baseline_kernel(a, b)
    result = np.array(simd_kernel(a, b, capabilities=capabilities))
    assert_allclose(result, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # In-place operation
    a = np_rng.standard_normal(ndim).astype(first_dtype)
    b = np_rng.standard_normal(ndim).astype(second_dtype)
    out_expected = np.zeros(ndim).astype(output_dtype)
    out_result = np.zeros(ndim).astype(output_dtype)
    baseline_kernel(a, b, out=out_expected)
    simd_kernel(a, b, out=out_result, capabilities=capabilities)
    assert_allclose(out_result, out_expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
@pytest.mark.parametrize("ndim", SETTINGS.dims)
def test_scale_holds_at_zero_and_negative_coefficients(
    capabilities, ndim: int, dtype: str, np_rng: np.random.Generator
):
    """Scale holds at zero and negative coefficients, and writes NumPy, Tensor and strided outputs."""
    baseline_kernel, simd_kernel, _ = KERNELS_EACH["scale"]

    a = np_rng.standard_normal(ndim).astype(dtype)

    # Standard alpha and beta
    alpha = np_rng.standard_normal(1).astype(np.float64).item()
    beta = np_rng.standard_normal(1).astype(np.float64).item()
    expected = baseline_kernel(a, alpha=alpha, beta=beta)
    result = np.array(simd_kernel(a, alpha=alpha, beta=beta, capabilities=capabilities))
    assert_allclose(result, expected.astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Zero alpha
    expected = baseline_kernel(a, alpha=0.0, beta=1.5)
    result = np.array(simd_kernel(a, alpha=0.0, beta=1.5, capabilities=capabilities))
    assert_allclose(result, expected.astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Zero beta
    expected = baseline_kernel(a, alpha=2.0, beta=0.0)
    result = np.array(simd_kernel(a, alpha=2.0, beta=0.0, capabilities=capabilities))
    assert_allclose(result, expected.astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Negative alpha and beta
    expected = baseline_kernel(a, alpha=-1.5, beta=-2.0)
    result = np.array(simd_kernel(a, alpha=-1.5, beta=-2.0, capabilities=capabilities))
    assert_allclose(result, expected.astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # out= with NumPy buffer
    out_np = np.zeros(ndim, dtype=dtype)
    ret = simd_kernel(a, alpha=alpha, beta=beta, out=out_np, capabilities=capabilities)
    assert ret is None
    assert_allclose(
        out_np, baseline_kernel(a, alpha=alpha, beta=beta).astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL
    )

    # out= with nk.Tensor buffer
    out_nk = nk.zeros((ndim,), dtype=dtype)
    ret = simd_kernel(a, alpha=alpha, beta=beta, out=out_nk, capabilities=capabilities)
    assert ret is None
    assert_allclose(
        np.asarray(out_nk),
        baseline_kernel(a, alpha=alpha, beta=beta).astype(np.float64),
        atol=NUMKONG_ATOL,
        rtol=NUMKONG_RTOL,
    )

    # out= shape mismatch raises
    with pytest.raises(ValueError, match="shapes don't match"):
        simd_kernel(a, alpha=alpha, beta=beta, out=np.zeros(ndim + 1, dtype=dtype), capabilities=capabilities)

    # out= into a non-contiguous 1D buffer is written correctly — the N-D walker honors strides
    # (consistent with add/multiply). Stride only matters when there is more than one element.
    if ndim > 1:
        spaced_out = np.zeros(ndim * 2, dtype=dtype)
        strided_out = spaced_out[::2]
        assert simd_kernel(a, alpha=alpha, beta=beta, out=strided_out, capabilities=capabilities) is None
        assert_allclose(
            strided_out,
            baseline_kernel(a, alpha=alpha, beta=beta).astype(np.float64),
            atol=NUMKONG_ATOL,
            rtol=NUMKONG_RTOL,
        )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
@pytest.mark.parametrize("ndim", SETTINGS.dims)
def test_add_holds_for_zero_equal_and_negative_operands(
    capabilities, ndim: int, dtype: str, np_rng: np.random.Generator
):
    """Add holds when one operand is zeros, both are the same vector, or both are negative."""
    baseline_kernel, simd_kernel, _ = KERNELS_EACH["add"]

    # Standard random
    a = np_rng.standard_normal(ndim).astype(dtype)
    b = np_rng.standard_normal(ndim).astype(dtype)
    expected = baseline_kernel(a, b)
    result = np.array(simd_kernel(a, b, capabilities=capabilities))
    assert_allclose(result, expected.astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # One vector is zeros
    b = np.zeros(ndim).astype(dtype)
    expected = baseline_kernel(a, b)
    result = np.array(simd_kernel(a, b, capabilities=capabilities))
    assert_allclose(result, expected.astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Both vectors the same
    expected = baseline_kernel(a, a)
    result = np.array(simd_kernel(a, a, capabilities=capabilities))
    assert_allclose(result, expected.astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Negative values
    a = -np.abs(np_rng.standard_normal(ndim).astype(dtype))
    b = -np.abs(np_rng.standard_normal(ndim).astype(dtype))
    expected = baseline_kernel(a, b)
    result = np.array(simd_kernel(a, b, capabilities=capabilities))
    assert_allclose(result, expected.astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", [pytest.param("float64", id="f64"), pytest.param("float32", id="f32")])
def test_add_reads_numpy_buffers(dtype: str, np_rng: np.random.Generator):
    """nk.add() accepts NumPy arrays directly via buffer protocol."""
    a = np_rng.standard_normal(50).astype(dtype)
    b = np_rng.standard_normal(50).astype(dtype)

    expected = a + b
    result = nk.add(a, b)
    result_np = np.asarray(result)

    assert_allclose(result_np, expected)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    "dtype", [pytest.param("float64", id="f64"), pytest.param("float32", id="f32"), pytest.param("float16", id="f16")]
)
def test_multiply_reads_numpy_buffers_and_keeps_negative_zeros(dtype: str, np_rng: np.random.Generator):
    """nk.multiply() accepts NumPy arrays directly via buffer protocol and keeps negative zeros."""
    a = np_rng.standard_normal(50).astype(dtype)
    b = np_rng.standard_normal(50).astype(dtype)
    a[:2], b[:2] = [-0.0, 0.0], [0.875, -0.875]

    expected = a * b
    result = nk.multiply(a, b)
    result_np = np.asarray(result)

    assert_allclose(result_np, expected)
    for actual, reference in (
        (result, expected),
        (nk.multiply(a, 0.875), a * 0.875),
        (nk.Tensor(a) * nk.Tensor(b), expected),
        (nk.Tensor(a) * 0.875, a * 0.875),
        (nk.scale(a), a),
        (-nk.Tensor(a), -a),
    ):
        np.testing.assert_array_equal(np.signbit(np.asarray(actual)), np.signbit(reference))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("kernel", [nk.add, nk.multiply], ids=["add", "multiply"])
def test_add_and_multiply_read_operands_as_the_dtypes_they_are_given(kernel):
    """`a_dtype` and `b_dtype` reread the bytes of an array before promotion, and have none to read in a number."""
    stored, others = np.array([1, 2, 250, 4], dtype=np.uint8), np.array([3, 5, 7, 9], dtype=np.uint8)
    signed = stored.view(np.int8)
    for actual, expected in (
        (kernel(stored, others, a_dtype="int8"), kernel(signed, others)),
        (kernel(others, stored, a_dtype=None, b_dtype="int8"), kernel(others, signed)),
        (kernel(stored, 2, a_dtype="int8"), kernel(signed, 2)),
        (kernel(2, stored, b_dtype="int8"), kernel(2, signed)),
    ):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    for operands, keyword in (((stored, others), "a_dtype"), ((2, stored), "b_dtype")):
        with pytest.raises(ValueError, match="dtype has itemsize 8 but buffer has itemsize 1"):
            kernel(*operands, **{keyword: "float64"})
        with pytest.raises(ValueError, match="Unsupported dtype"):
            kernel(*operands, **{keyword: "int7"})
    with pytest.raises(TypeError, match="a_dtype reads the bytes of an array"):
        kernel(2, stored, a_dtype="int8")


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("kernel", [nk.add, nk.multiply], ids=["add", "multiply"])
@pytest.mark.parametrize(
    ("dtype", "out_dtype"), [("float32", "float64"), ("float64", "float32"), ("uint8", "float32"), ("float32", "int16")]
)
def test_add_and_multiply_by_a_number_convert_the_array_to_out_dtype(kernel, dtype: str, out_dtype: str):
    """With a number, `out_dtype` converts the array before the kernel runs, strided or not, and into `out` alike."""
    stored = np.arange(1, 41, dtype=dtype).reshape(5, 8)
    for array in (stored, stored[:, ::2], stored[::-1].T):
        expected = (array + 2 if kernel is nk.add else array * 2).astype(out_dtype)
        actual = np.asarray(kernel(array, 2, out_dtype=out_dtype))
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
        scattered = np.zeros((*array.shape, 2), dtype="float64")
        assert kernel(2, array, out=scattered[..., 0], out_dtype=out_dtype) is None
        np.testing.assert_array_equal(scattered[..., 0], expected)
        assert not scattered[..., 1].any()


@pytest.mark.parametrize("kernel", [nk.add, nk.multiply], ids=["add", "multiply"])
@pytest.mark.parametrize("dtype", ["int4", "uint4", "uint1"])
def test_add_and_multiply_refuse_to_convert_packed_operands(kernel, dtype: str):
    """A packed operand has no kernel in its own dtype, and is refused in any other instead of losing values."""
    packed = nk.ones((8,), dtype=dtype)
    plain = nk.ones((packed.nbytes,), dtype="u8")
    for call in (
        lambda: kernel(packed, plain),
        lambda: kernel(plain, packed),
        lambda: kernel(plain, plain, a_dtype=dtype),
        lambda: kernel(packed, packed, out_dtype="f32"),
        lambda: kernel(packed, 2, out_dtype="f32"),
    ):
        with pytest.raises(ValueError, match=f"packed operands cannot be converted, got .*'{packed.dtype}'"):
            call()
    for call in (lambda: kernel(packed, 2), lambda: kernel(plain, 2, out_dtype=dtype)):
        with pytest.raises(nk.MissingKernelError):
            call()


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_multiply_out_ignores_previous_contents():
    """nk.multiply() never reads what `out` held, whether contiguous, strided or aliased."""
    a = np.array([2.0, np.inf, -3.0, 0.5] * 3, dtype="float32")
    b = np.full_like(a, 3.0)
    expected = a * b

    out = np.full_like(a, np.nan)
    assert nk.multiply(a, b, out=out) is None
    assert_allclose(out, expected)

    strided = np.full(a.size * 2, np.inf, dtype=a.dtype)
    assert nk.multiply(a, b, out=strided[::2]) is None
    assert_allclose(strided[::2], expected)
    assert np.isinf(strided[1::2]).all()

    aliased = a.copy()
    assert nk.multiply(aliased, b, out=aliased) is None
    assert_allclose(aliased, expected)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", [pytest.param("float64", id="f64"), pytest.param("float32", id="f32")])
def test_blend_reads_and_writes_numpy_buffers(dtype: str, np_rng: np.random.Generator):
    """nk.blend() accepts NumPy arrays directly via buffer protocol, including out=."""
    a = np_rng.standard_normal(50).astype(dtype)
    b = np_rng.standard_normal(50).astype(dtype)
    alpha = 2.0
    beta = 0.5

    expected = alpha * a + beta * b
    result = nk.blend(a, b, alpha=alpha, beta=beta)
    result_np = np.asarray(result)
    assert_allclose(result_np, expected)

    # out= with NumPy buffer
    out_np = np.zeros(50, dtype=dtype)
    ret = nk.blend(a, b, alpha=alpha, beta=beta, out=out_np)
    assert ret is None
    assert_allclose(out_np, expected)

    # out= with nk.Tensor buffer
    out_nk = nk.zeros((50,), dtype=dtype)
    ret = nk.blend(a, b, alpha=alpha, beta=beta, out=out_nk)
    assert ret is None
    assert_allclose(np.asarray(out_nk), expected)

    # out= shape mismatch raises
    with pytest.raises(ValueError, match="shapes don't match"):
        nk.blend(a, b, alpha=alpha, beta=beta, out=np.zeros(49, dtype=dtype))

    # out= into a non-contiguous 1D buffer is written correctly — the N-D walker honors strides
    spaced_out = np.zeros(100, dtype=dtype)
    strided_out = spaced_out[::2]
    assert nk.blend(a, b, alpha=alpha, beta=beta, out=strided_out) is None
    assert_allclose(strided_out, expected)


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_add_of_twos_and_threes_is_five(capabilities, ndim: int, dtype: str):
    """add(full(2), full(3)) ~ 5."""
    a = nk.full((ndim,), 2.0, dtype=dtype)
    b = nk.full((ndim,), 3.0, dtype=dtype)
    result = list(nk.add(a, b, capabilities=capabilities))
    for i in range(ndim):
        assert abs(result[i] - 5.0) < NUMKONG_ATOL, f"add(2,3) at {i} = {result[i]}"


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_multiply_of_twos_and_threes_is_six(capabilities, ndim: int, dtype: str):
    """multiply(full(2), full(3)) ~ 6."""
    a = nk.full((ndim,), 2.0, dtype=dtype)
    b = nk.full((ndim,), 3.0, dtype=dtype)
    result = list(nk.multiply(a, b, capabilities=capabilities))
    for i in range(ndim):
        assert abs(result[i] - 6.0) < NUMKONG_ATOL, f"multiply(2,3) at {i} = {result[i]}"


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_scale_by_one_is_the_identity(capabilities, ndim: int, dtype: str):
    """scale(v, alpha=1, beta=0) ~ v."""
    input_vector = nk.full((ndim,), 7.5, dtype=dtype)
    result = list(nk.scale(input_vector, alpha=1.0, beta=0.0, capabilities=capabilities))
    for i in range(ndim):
        assert abs(result[i] - 7.5) < NUMKONG_ATOL, f"scale(7.5, 1, 0) at {i} = {result[i]}"


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", [pytest.param("float16", id="f16"), pytest.param("float32", id="f32")])
def test_scale_rejects_mismatched_output_dtype(dtype: str):
    """nk.scale() refuses an `out` of another dtype before writing a byte of it."""
    values = np.array([0.0, 0.5, 1.0, 1.5], dtype=dtype)
    storage = np.full(values.nbytes, 0xA5, dtype=np.uint8)

    with pytest.raises(TypeError, match="out dtype"):
        nk.scale(values, alpha=2.0, out=storage[: values.size])

    np.testing.assert_array_equal(storage, np.full_like(storage, 0xA5))


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_blend_of_constants_is_their_weighted_sum(capabilities, ndim: int, dtype: str):
    """blend(full(a), full(b), alpha=2, beta=3) ~ 2a + 3b."""
    a_val, b_val = 4.0, 5.0
    a = nk.full((ndim,), a_val, dtype=dtype)
    b = nk.full((ndim,), b_val, dtype=dtype)
    expected = 2.0 * a_val + 3.0 * b_val  # 23.0
    result = list(nk.blend(a, b, alpha=2.0, beta=3.0, capabilities=capabilities))
    for i in range(ndim):
        assert abs(result[i] - expected) < NUMKONG_ATOL, f"blend[{i}] = {result[i]}, expected {expected}"


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    "dtype", [pytest.param("float32", id="f32"), pytest.param("bfloat16", id="bf16"), pytest.param("e4m3", id="e4m3")]
)
@pytest.mark.parametrize("shape", [(1, 8), (3, 100), (8, 128), (5, 63)])
@pytest.mark.parametrize("with_up", [False, True])
def test_swiglu_and_silu_match_the_float64_reference(capabilities, shape, with_up, dtype, np_rng: np.random.Generator):
    """Test nk.swiglu() (and plain SiLU when up=None) against a float64 reference."""
    gate_raw, gate_base = make_random(shape, dtype, np_rng)
    nk_gate = make_nk(gate_raw, dtype)
    if with_up:
        up_raw, up_base = make_random(shape, dtype, np_rng)
        nk_up = make_nk(up_raw, dtype)
    else:
        nk_up, up_base = None, None
    gate_scale, output_scale = (0.75, 0.5) if dtype == "e4m3" else (1.0, 1.0)

    result = nk.swiglu(nk_gate, nk_up, gate_scale=gate_scale, output_scale=output_scale, capabilities=capabilities)
    y = np.asarray(result if dtype == "float32" else result.cast("f32"))

    expected = baseline_swiglu(gate_base, up_base, gate_scale, output_scale)
    if dtype != "float32":  # round the reference through the lossy output dtype (matches what the kernel stores)
        expected = np.asarray(
            nk.Tensor(np.ascontiguousarray(expected.astype(np.float32))).cast(dtype).cast("f32")
        ).astype(np.float64)
    atol, rtol = tolerances_for_dtype(dtype)
    assert_allclose(y, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    "dtype", [pytest.param("float32", id="f32"), pytest.param("bfloat16", id="bf16"), pytest.param("e4m3", id="e4m3")]
)
@pytest.mark.parametrize(
    ("shape", "groups"),
    [(shape, groups) for groups in (1, 2) for shape in [(1, 8), (3, 100), (8, 128), (7, 63)] if shape[1] % groups == 0],
)
@pytest.mark.parametrize("with_gamma", [False, True])
def test_rmsnorm_matches_the_float64_reference(
    capabilities, shape, groups, with_gamma, dtype, np_rng: np.random.Generator
):
    """Test nk.rmsnorm() against a float64 reference; low-precision dtypes use dtype-aware tolerances."""
    columns = shape[1] // groups
    x_raw, x_base = make_random(shape, dtype, np_rng)
    nk_x = make_nk(x_raw, dtype)
    gamma, _ = make_random((columns,), "float32", np_rng) if with_gamma else (None, None)

    result = nk.rmsnorm(nk_x, gamma, groups=groups, epsilon=1e-6, capabilities=capabilities)
    y = np.asarray(result if dtype == "float32" else result.cast("f32"))

    expected = baseline_rmsnorm(x_base, gamma, groups, 1e-6)
    if dtype != "float32":  # round the reference through the lossy output dtype (matches what the kernel stores)
        expected = np.asarray(
            nk.Tensor(np.ascontiguousarray(expected.astype(np.float32))).cast(dtype).cast("f32")
        ).astype(np.float64)
    atol, rtol = tolerances_for_dtype(dtype)
    assert_allclose(y, expected, atol=atol, rtol=rtol)


def test_rmsnorm_normalizes_a_strided_qk_view(np_rng: np.random.Generator):
    """Unit QK-norm shape: a strided [tokens, depth] view of a fused [tokens, 3*hidden] buffer."""
    tokens, hidden = 5, 96
    qkv = np_rng.standard_normal((tokens, 3 * hidden)).astype(np.float32)
    q_view = qkv[:, 0:hidden]  # row stride = 3*hidden*4 bytes
    heads = 3
    out = np.asarray(nk.rmsnorm(q_view, None, groups=heads, epsilon=1e-6, capabilities=nk.Capability.SERIAL))
    expected = baseline_rmsnorm(np.ascontiguousarray(q_view), None, heads, 1e-6)
    assert_allclose(out, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_rmscast_int8_rounds_and_saturates():
    """Values of ±8 make the inverse RMS about 1/8, so each int8 output is ±gamma, rounded and saturated.

    Gammas keep clear of ties, as the inverse RMS is an estimate an ulp below exact.
    """
    x = np.array([[8, -8, 8, -8, 8, -8, 8, -8]], dtype=np.int32)
    gamma = np.array([0.25, 1.75, 2.25, -2.25, 126.25, 127.75, 300.0, -300.0], dtype=np.float32)
    y = np.asarray(nk.rmscast(x, gamma, dtype="i8"))
    np.testing.assert_array_equal(y, np.array([[0, -2, 2, 2, 126, -128, 127, 127]], dtype=np.int8))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_gpu
@pytest.mark.parametrize(
    "verb",
    ["add", "rmscast", "swiglu"]
    + [pytest.param(verb, marks=requires_cuda_or_rocm) for verb in ("scale", "blend", "fma", "rmsnorm")],
)
def test_elementwise_verbs_on_a_gpu_match_the_cpu(verb: str, np_rng: np.random.Generator):
    """Each verb with GPU kernels runs there into `out=`, reading α and β from 0-D Tensors the device reaches.

    Metal has no float32 kernels for scale, blend, fma and rmsnorm.
    """
    a, b, c = (np_rng.standard_normal((7, 96)).astype(np.float32) for _ in range(3))
    calls = {
        "add": lambda put, **kw: nk.add(put(a), put(b), **kw),
        "scale": lambda put, **kw: nk.scale(put(a), alpha=put(0.5), beta=put(-2.0), **kw),
        "blend": lambda put, **kw: nk.blend(put(a), put(b), alpha=put(0.5), beta=put(-2.0), **kw),
        "fma": lambda put, **kw: nk.fma(put(a), put(b), put(c), alpha=put(0.5), beta=put(-2.0), **kw),
        "rmsnorm": lambda put, **kw: nk.rmsnorm(put(a), **kw),
        "rmscast": lambda put, **kw: nk.rmscast(put(a), dtype="bf16", **kw),
        "swiglu": lambda put, **kw: nk.swiglu(put(a), put(b), **kw),
    }
    expected = calls[verb](lambda value: value)
    out = nk.zeros(expected.shape, dtype=expected.dtype).copy(capabilities=GPU)
    calls[verb](
        lambda value: nk.Tensor(np.asarray(value, dtype=np.float32)).copy(capabilities=GPU), out=out, capabilities=GPU
    )
    nk.stream_synchronize(GPU)
    tolerance = 1e-2 if verb == "rmscast" else 1e-5
    assert_allclose(np.asarray(out.cast("f32")), np.asarray(expected.cast("f32")), tolerance, tolerance)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("kernel", ["add", "multiply"])
@pytest.mark.parametrize("second_is_scalar", [True, False], ids=["scalar_b", "array_b"])
def test_strided_out_of_another_dtype_is_scattered(capabilities, kernel: str, second_is_scalar: bool):
    """A strided `out` of a differing dtype must be scattered, not packed over its neighbours.

    The scalar and array forms of `b` select different implementations, and each of
    `add`/`multiply` has its own pair, so this covers all four writeback paths.
    """
    simd_kernel = getattr(nk, kernel)
    first = np.arange(6, dtype=np.int16)
    second = 5 if second_is_scalar else np.arange(6, dtype=np.int16)
    expected = first + second if kernel == "add" else first * second

    # Column 0 of a 2-column array: same shape as the input, stride of two float64s.
    surrounding = np.zeros((6, 2), dtype=np.float64)
    simd_kernel(first, second, out=surrounding[:, 0], capabilities=capabilities)
    assert_allclose(surrounding[:, 0], expected.astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)
    assert not surrounding[:, 1].any(), "writeback spilled into the neighbouring column"

    # Reversed view exercises the negative-stride path.
    reversed_out = np.flip(np.zeros(6, dtype=np.float64))
    simd_kernel(first, second, out=reversed_out, capabilities=capabilities)
    assert_allclose(reversed_out, expected.astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # A packed `out` must still take the single bulk-cast path.
    contiguous_out = np.zeros(6, dtype=np.float64)
    simd_kernel(first, second, out=contiguous_out, capabilities=capabilities)
    assert_allclose(contiguous_out, expected.astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("kernel", ["add", "multiply"])
def test_strided_out_covers_ranks_two_and_three(kernel: str):
    """Rank-2 and rank-3 outputs cover both a fully scattered tail and a partially packed one."""
    simd_kernel = getattr(nk, kernel)

    # Rank 2, innermost dimension strided: no contiguous tail at all.
    first = np.arange(12, dtype=np.int16).reshape(3, 4)
    expected = first + 2 if kernel == "add" else first * 2
    surrounding = np.zeros((3, 4, 2), dtype=np.float64)
    simd_kernel(first, 2, out=surrounding[:, :, 0])
    assert_allclose(surrounding[:, :, 0], expected.astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)
    assert not surrounding[:, :, 1].any(), "writeback spilled into the neighbouring column"

    # Rank 3 with a packed innermost pair: recursion plus a bulk slice per row.
    first = np.arange(24, dtype=np.int16).reshape(2, 6, 2)
    expected = first + 3 if kernel == "add" else first * 3
    surrounding = np.zeros((2, 6, 4), dtype=np.float64)
    simd_kernel(first, 3, out=surrounding[:, :, 0:2])
    assert_allclose(surrounding[:, :, 0:2], expected.astype(np.float64), atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)
    assert not surrounding[:, :, 2:].any(), "writeback spilled past the requested columns"


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    ("dtype", "distinct_values"),
    [pytest.param("uint4", 8, id="uint4"), pytest.param("int4", 8, id="int4"), pytest.param("uint1", 2, id="uint1")],
)
def test_packed_out_must_be_contiguous(dtype: str, distinct_values: int):
    """Sub-byte dtypes have no per-value byte stride, so only a packed `out` can be filled."""
    first = np.arange(8, dtype=np.uint8) % distinct_values

    packed_out = nk.zeros(first.shape, dtype=dtype)
    nk.add(first, 0, out=packed_out)
    assert_allclose(np.asarray(nk.cast(packed_out, "u8")), first, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    rows, spaced_out = np.stack([first, first]), nk.zeros((4, first.size), dtype=dtype)
    with pytest.raises(ValueError, match="C-contiguous"):
        nk.add(rows, 0, out=spaced_out[::2])


def baseline_swiglu_gradients(gate, up, y_gradient, gate_scale, output_scale):
    """NumPy float64 reference for the SwiGLU gradients over the rounded inputs."""
    z = np.asarray(gate, dtype=np.float64) * gate_scale
    sigmoid = 1.0 / (1.0 + np.exp(-z))
    t = np.asarray(y_gradient, dtype=np.float64) * output_scale
    u = 1.0 if up is None else np.asarray(up, dtype=np.float64)
    return t * u * gate_scale * sigmoid * (1.0 + z * (1.0 - sigmoid)), t * z * sigmoid


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", [pytest.param("float32", id="f32"), pytest.param("bfloat16", id="bf16")])
@pytest.mark.parametrize("with_up", [False, True])
@pytest.mark.parametrize("threads", [1, 3])
def test_swiglu_gradients_land_in_fused_slices(capabilities, dtype, with_up, threads, np_rng: np.random.Generator):
    """nk.swiglu_gradients() writes both gradients into halves of one fused buffer, as a block's backward does,
    over enough rows for several tiles to write the two halves at once."""
    rows, columns = 257, 72
    gate_raw, gate_base = make_random((rows, columns), dtype, np_rng)
    with pytest.raises(ValueError):  # strides reach the kernel as byte counts, never negative
        nk.swiglu_gradients(
            np.flipud(np.zeros((rows, columns), np.float32)), None, np.zeros((rows, columns), np.float32)
        )
    up_raw, up_base = make_random((rows, columns), dtype, np_rng) if with_up else (None, None)
    y_gradient = np_rng.standard_normal((rows, columns)).astype(np.float32)
    fused = np.full((rows, 2 * columns), np.nan, dtype=np.float32)
    gate_gradient, up_gradient = nk.swiglu_gradients(
        make_nk(gate_raw, dtype),
        make_nk(up_raw, dtype) if with_up else None,
        y_gradient,
        gate_gradient=fused[:, :columns],
        up_gradient=fused[:, columns:],
        gate_scale=0.75,
        output_scale=1.5,
        stream=nk.Stream.cpu(threads),
        capabilities=capabilities,
    )
    expected_gate, expected_up = baseline_swiglu_gradients(gate_base, up_base, y_gradient, 0.75, 1.5)
    assert_allclose(fused[:, :columns], expected_gate, atol=1e-5, rtol=1e-4)
    if with_up:
        assert_allclose(fused[:, columns:], expected_up, atol=1e-5, rtol=1e-4)
    else:
        assert up_gradient is None and np.isnan(fused[:, columns:]).all()


def baseline_rmsnorm_gradients(x, gamma, y_gradient, groups, epsilon):
    """NumPy float64 reference for the grouped RMSNorm gradients over the rounded input."""
    rows, width = x.shape
    columns = width // groups
    x = np.asarray(x, dtype=np.float64).reshape(rows, groups, columns)
    dy = np.asarray(y_gradient, dtype=np.float64).reshape(rows, groups, columns)
    gain = np.ones(columns) if gamma is None else np.asarray(gamma, dtype=np.float64)
    s = 1.0 / np.sqrt(np.mean(x * x, axis=2, keepdims=True) + epsilon)
    g = gain * dy
    x_gradient = s * g - x * s**3 * np.sum(g * x, axis=2, keepdims=True) / columns
    return x_gradient.reshape(rows, width), np.sum(dy * x * s, axis=(0, 1))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", [pytest.param("float32", id="f32"), pytest.param("bfloat16", id="bf16")])
@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("with_gamma", [False, True])
def test_rmsnorm_gradients_match_the_float64_reference(
    capabilities, dtype, groups, with_gamma, np_rng: np.random.Generator
):
    """nk.rmsnorm_gradients() against float64, over enough rows for several 256-row gamma partials."""
    rows, width = 600, 96
    columns = width // groups
    x_raw, x_base = make_random((rows, width), dtype, np_rng)
    gamma, _ = make_random((columns,), "float32", np_rng) if with_gamma else (None, None)
    y_gradient = np_rng.standard_normal((rows, width)).astype(np.float32)
    x_gradient, gamma_gradient = nk.rmsnorm_gradients(
        make_nk(x_raw, dtype), gamma, y_gradient, groups=groups, epsilon=1e-6, capabilities=capabilities
    )
    expected_x, expected_gamma = baseline_rmsnorm_gradients(x_base, gamma, y_gradient, groups, 1e-6)
    assert_allclose(np.asarray(x_gradient), expected_x, atol=1e-4, rtol=1e-4)
    if with_gamma:
        assert_allclose(np.asarray(gamma_gradient), expected_gamma, atol=1e-3, rtol=1e-4)
    else:
        assert gamma_gradient is None
    # Rows of no columns, with an empty gain gradient given, have nothing to compute
    empty = np.zeros((1, 0), dtype=np.float32)
    nk.rmsnorm_gradients(
        empty,
        np.zeros(0, dtype=np.float32),
        empty,
        gamma_gradient=np.zeros(0, dtype=np.float32),
        stream=nk.Stream.cpu(3),
    )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_rmsnorm_gamma_gradient_stays_bounded_on_any_thread_count(capabilities, np_rng: np.random.Generator):
    """The gamma gradient sums partials of 256 rows, within the float32 accumulation bound on any thread count, also
    where its terms overflow float32 and cancel within one 256-row slice or only across two."""
    x = np_rng.standard_normal((1000, 64)).astype(np.float32)
    gamma = np_rng.standard_normal(64).astype(np.float32)
    y_gradient = np_rng.standard_normal((1000, 64)).astype(np.float32)
    cancelling = np.ones((512, 2), dtype=np.float32), np.ones(2, dtype=np.float32)
    cancelling_gradient = np.empty((512, 2), dtype=np.float32)
    cancelling_gradient[:, 0] = np.tile(np.repeat(np.float32([2**127, -(2**127)]), 2), 128)
    cancelling_gradient[:, 1] = np.repeat(np.float32([2**120, -(2**120)]), 256)
    # The terms reach 2**127 each, so cancelling to zero leaves at most a few of their low bits
    cancelling_bound = 512 * 2.0**127 * 2.0**-40
    cases = ((x, gamma, y_gradient, 1e-6, None), (*cancelling, cancelling_gradient, 0.0, cancelling_bound))
    for x_values, gain, gradient, epsilon, atol in cases:
        runs = [
            nk.rmsnorm_gradients(
                x_values, gain, gradient, epsilon=epsilon, stream=nk.Stream.cpu(threads), capabilities=capabilities
            )
            for threads in (1, 3, 0)
        ]
        for x_gradient, gamma_gradient in runs[1:]:
            assert_allclose(np.asarray(x_gradient), np.asarray(runs[0][0]), atol=atol)
            assert_allclose(np.asarray(gamma_gradient), np.asarray(runs[0][1]), atol=atol)
    # An output over y_gradient matches one written apart, even where the gain gradient retries
    aliased_gradient = cancelling_gradient.copy()
    _, aliased_gamma = nk.rmsnorm_gradients(
        *cancelling,
        aliased_gradient,
        out=aliased_gradient,
        epsilon=0.0,
        stream=nk.Stream.cpu(3),
        capabilities=capabilities,
    )
    assert_allclose(aliased_gradient, np.asarray(runs[0][0]), atol=cancelling_bound)
    assert_allclose(np.asarray(aliased_gamma), np.asarray(runs[0][1]), atol=cancelling_bound)
    assert np.all(np.abs(np.asarray(runs[0][1], dtype=np.float64)) <= cancelling_bound)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", [pytest.param("float32", id="f32"), pytest.param("bfloat16", id="bf16")])
@pytest.mark.parametrize("classes", [7, 300, 1000])
def test_crossentropy_matches_the_float64_reference(capabilities, dtype, classes, np_rng: np.random.Generator):
    """Losses, log-sum-exp and the scaled gradient of one pass, with an ignored target of -100."""
    rows = 9
    logits_raw, logits_base = make_random((rows, classes), dtype, np_rng)
    logits_base = np.asarray(logits_base, dtype=np.float64)
    targets = np_rng.integers(0, classes, rows).astype(np.int32)
    targets[3] = -100
    shifted = logits_base - logits_base.max(axis=1, keepdims=True)
    log_sum_exp = np.log(np.exp(shifted).sum(axis=1)) + logits_base.max(axis=1)
    kept = targets >= 0
    expected_losses = np.where(kept, log_sum_exp - logits_base[np.arange(rows), np.maximum(targets, 0)], 0.0)
    expected_gradient = np.exp(logits_base - log_sum_exp[:, None])
    expected_gradient[np.flatnonzero(kept), targets[kept]] -= 1.0
    expected_gradient[~kept] = 0.0
    expected_gradient /= rows

    logits = make_nk(logits_raw, dtype)
    lse = np.zeros(rows, dtype=np.float32)
    losses = np.asarray(
        nk.crossentropy(logits, targets, log_sum_exp=lse, stream=nk.Stream.cpu(2), capabilities=capabilities)
    )
    assert_allclose(losses, expected_losses, atol=1e-5, rtol=1e-5)
    assert_allclose(lse[kept], log_sum_exp[kept], atol=1e-5, rtol=1e-5)

    pass_losses = np.zeros(rows, dtype=np.float32)
    gradient = nk.crossentropy_gradients(
        logits, targets, losses=pass_losses, scale=1 / rows, stream=nk.Stream.cpu(2), capabilities=capabilities
    )
    assert_allclose(np.asarray(gradient), expected_gradient, atol=1e-6, rtol=1e-4)
    assert_allclose(pass_losses, losses)

    read_only_matrix, read_only_vector = np.zeros((rows, classes), dtype=np.float32), np.zeros(rows, dtype=np.float32)
    read_only_matrix.flags.writeable = read_only_vector.flags.writeable = False
    with pytest.raises((BufferError, ValueError, TypeError)):
        nk.crossentropy_gradients(logits, targets, out=read_only_matrix, capabilities=capabilities)
    with pytest.raises((BufferError, ValueError, TypeError)):
        nk.crossentropy(logits, targets, log_sum_exp=read_only_vector, capabilities=capabilities)

    if dtype == "float32":  # the gradient may overwrite float32 logits in place
        in_place = logits_raw.copy()
        in_place_result = nk.crossentropy_gradients(
            in_place, targets, out=in_place, scale=1 / rows, capabilities=capabilities
        )
        assert in_place_result is None
        assert_allclose(in_place, np.asarray(gradient))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("kernel", ["scale", "add", "fma", "swiglu"])
def test_elementwise_threads_stay_within_tolerance(capabilities, kernel: str, np_rng: np.random.Generator):
    """Every each op splits rows across a CPU stream within float32 tolerance of one thread, strided outputs included."""
    a, b, c = (np_rng.standard_normal((300, 70)).astype(np.float32) for _ in range(3))
    calls = {
        "scale": lambda out, threads: nk.scale(a, alpha=2.0, beta=1.0, out=out, stream=nk.Stream.cpu(threads)),
        "add": lambda out, threads: nk.add(a, b, out=out, stream=nk.Stream.cpu(threads)),
        "fma": lambda out, threads: nk.fma(a, b, c, alpha=0.5, beta=2.0, out=out, stream=nk.Stream.cpu(threads)),
        "swiglu": lambda out, threads: nk.swiglu(a, b, out=out, stream=nk.Stream.cpu(threads)),
    }
    outputs = [np.zeros((300, 140), dtype=np.float32) for _ in range(3)]
    for output, threads in zip(outputs, (1, 4, 0)):
        calls[kernel](output[:, :70], threads)
    assert_allclose(outputs[1], outputs[0])
    assert_allclose(outputs[2], outputs[0])
    # A reversed input overlapping the next output row in one allocation runs as on one thread
    if kernel == "scale":
        shared_storage = [np_rng.standard_normal(300 * 70 + 69).astype(np.float32)]
        shared_storage.append(shared_storage[0].copy())
        for storage, threads in zip(shared_storage, (1, 4)):
            nk.scale(
                np.fliplr(storage[:21000].reshape(300, 70)),
                alpha=2.0,
                beta=1.0,
                out=storage[69:].reshape(300, 70),
                stream=nk.Stream.cpu(threads),
            )
        assert_allclose(shared_storage[1], shared_storage[0])
        read_only = np.zeros((300, 70), dtype=np.float32)
        read_only.flags.writeable = False
        with pytest.raises((BufferError, ValueError, TypeError)):
            nk.scale(a, alpha=2.0, beta=1.0, out=read_only)
    # Rows that all land in one writable row leave the last input row there, as one thread does
    shared = [np.zeros(70, dtype=np.float32) for _ in range(2)]
    for row, threads in zip(shared, (1, 4)):
        calls[kernel](np.lib.stride_tricks.as_strided(row, shape=(300, 70), strides=(0, 4), writeable=True), threads)
    assert_allclose(shared[1], shared[0])


BINDING_REFUSALS = (TypeError, ValueError, LookupError, BufferError)
"""The exception types the bindings refuse operands with: a dtype, a shape or layout, a missing kernel, and memory
they may not read or write."""

BINDING_SWEEP_DTYPES = ("float32",) * 5 + ("float16", "float64", "complex64", "int32")
"""Pool dtypes of the binding sweep, float32 the most often, as most verbs take nothing else."""


def axis_slice(rng: np.random.Generator, length: int, extent: int, step: int) -> slice:
    """A slice of `extent` items `step` apart, reversed when `step` is negative, at a random start within `length`."""
    span = (extent - 1) * abs(step) + 1 if extent else 0
    start = int(rng.integers(0, length - span + 1))
    if step > 0 or not extent:
        return slice(start, start + span, abs(step))
    return slice(start + span - 1, start - 1 if start else None, step)


def random_view(rng: np.random.Generator, pool, rows: int, columns: int):
    """A random [rows, columns] view of `pool`: rows forward, reversed or every other, columns a slice that may run
    backwards or skip, sometimes the transpose of a [columns, rows] block, and sometimes read-only."""
    transposed = rng.random() < 0.2
    row_step, column_step = int(rng.choice([1, 1, 2, -1])), int(rng.choice([1, 1, 1, -1, 2]))
    extents = (columns, rows) if transposed else (rows, columns)
    block = pool[
        axis_slice(rng, pool.shape[0], extents[0], row_step), axis_slice(rng, pool.shape[1], extents[1], column_step)
    ]
    block = block.T if transposed else block
    if rng.random() < 0.05:
        read_only = block.view()
        read_only.flags.writeable = False
        return read_only
    return block


def random_pool(rng: np.random.Generator, dtype: str, shape=(96, 160)):
    """A shared allocation of `dtype` holding values in [-2, 2), with imaginary parts for complex dtypes."""
    values = rng.uniform(-2, 2, shape)
    if np.issubdtype(np.dtype(dtype), np.complexfloating):
        values = values + 1j * rng.uniform(-2, 2, shape)
    return values.astype(dtype)


def assert_refused_or_matching(call, inputs, expected_of, outputs, tolerance: float = 1e-3):
    """Runs `call`, which must raise one of `BINDING_REFUSALS` or write the arrays `outputs` returns to what
    `expected_of` computes in float64, or complex128, from copies of `inputs` taken before it ran."""
    widen = lambda copy: copy.astype(np.complex128 if np.iscomplexobj(copy) else np.float64)
    copies = [None if view is None else widen(np.array(view, copy=True)) for view in inputs]
    try:
        returned = call()
    except BINDING_REFUSALS:
        return
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")  # empty rows have no mean
        expected = expected_of(*copies)
    for actual, reference in zip(outputs(returned), expected):
        actual = widen(np.asarray(actual))
        scale = max(1.0, float(np.nanmax(np.abs(reference), initial=0.0)))
        np.testing.assert_allclose(actual, reference, rtol=tolerance, atol=0.1 * tolerance * scale, equal_nan=True)


def crossentropy_baseline(logits, targets):
    """Float64 losses and gradients of crossentropy() rows, zero for the targets outside the classes."""
    rows, columns = logits.shape
    kept = (targets >= 0) & (targets < columns)
    maximum = logits.max(axis=1, initial=-np.inf)
    log_sum_exp = np.log(np.exp(logits - maximum[:, None]).sum(axis=1)) + maximum
    picked = np.where(kept, targets, 0).astype(np.int64)
    target_logits = logits[np.arange(rows), picked] if columns else np.zeros(rows)
    gradient = np.exp(logits - log_sum_exp[:, None])
    gradient[np.flatnonzero(kept), picked[kept]] -= 1.0
    gradient[~kept] = 0.0
    return np.where(kept, log_sum_exp - target_logits, 0.0), gradient


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("seed", range(200))
@pytest.mark.parametrize(
    "verb",
    ["swiglu", "silu", "rmsnorm", "swiglu_gradients", "rmsnorm_gradients", "crossentropy", "crossentropy_gradients"],
)
def test_training_verbs_refuse_or_match_over_random_views(capabilities, verb: str, seed: int):
    """Random views over shared allocations, of reversed and skipping strides, transposed axes, overlapping and
    disjoint slices, other dtypes, read-only buffers and empty extents: each verb refuses them with a documented
    exception type or matches the float64 reference over the inputs as they were before the call."""
    rng = np.random.default_rng(seed)
    dtype = str(rng.choice(BINDING_SWEEP_DTYPES))
    pool = random_pool(rng, dtype)
    floats = pool if dtype == "float32" else random_pool(rng, "float32")
    rows, columns = int(rng.choice([0, 1, 3, 7])), int(rng.choice([0, 1, 5, 16, 33]))
    first, second = random_view(rng, pool, rows, columns), random_view(rng, pool, rows, columns)
    gradient, (gain, *_) = random_view(rng, floats, rows, columns), random_view(rng, floats, 1, columns)
    out = first if rng.random() < 0.1 else random_view(rng, floats, rows, columns)
    spare, (gain_gradient, *_) = random_view(rng, floats, rows, columns), random_view(rng, floats, 1, columns)
    losses, *_ = random_view(rng, floats, 1, rows)
    targets = rng.integers(-1, columns + 2, rows).astype(str(rng.choice(["int32", "uint32", "int64"])))
    up = second if verb == "swiglu" else None
    calls = {
        "swiglu": lambda: nk.swiglu(first, up, out=out, gate_scale=0.5, output_scale=2.0, capabilities=capabilities),
        "rmsnorm": lambda: nk.rmsnorm(first, gain, out=out, capabilities=capabilities),
        "swiglu_gradients": lambda: nk.swiglu_gradients(
            first,
            second,
            gradient,
            gate_gradient=out,
            up_gradient=spare,
            gate_scale=0.5,
            output_scale=2.0,
            capabilities=capabilities,
        ),
        "rmsnorm_gradients": lambda: nk.rmsnorm_gradients(
            first, gain, gradient, out=out, gamma_gradient=gain_gradient, capabilities=capabilities
        ),
        "crossentropy": lambda: nk.crossentropy(first, targets, out=losses, capabilities=capabilities),
        "crossentropy_gradients": lambda: nk.crossentropy_gradients(
            first, targets, out=out, losses=losses, capabilities=capabilities
        ),
    }
    if verb in ("swiglu", "silu"):
        assert_refused_or_matching(
            calls["swiglu"], [first, up], lambda gate, up: [baseline_swiglu(gate, up, 0.5, 2.0)], lambda _: [out]
        )
    elif verb == "rmsnorm":
        assert_refused_or_matching(
            calls[verb], [first, gain], lambda x, gamma: [baseline_rmsnorm(x, gamma, 1, 1e-6)], lambda _: [out]
        )
    elif verb == "swiglu_gradients":
        assert_refused_or_matching(
            calls[verb],
            [first, second, gradient],
            lambda gate, up, dy: list(baseline_swiglu_gradients(gate, up, dy, 0.5, 2.0)),
            lambda _: [out, spare],
        )
    elif verb == "rmsnorm_gradients":
        assert_refused_or_matching(
            calls[verb],
            [first, gain, gradient],
            lambda x, gamma, dy: list(baseline_rmsnorm_gradients(x, gamma, dy, 1, 1e-6)),
            lambda _: [out, gain_gradient],
        )
    elif verb == "crossentropy":
        assert_refused_or_matching(
            calls[verb],
            [first, targets],
            crossentropy_baseline,
            lambda _: [losses],
        )
    else:
        assert_refused_or_matching(
            calls[verb],
            [first, targets],
            lambda logits, targets: tuple(reversed(crossentropy_baseline(logits, targets))),
            lambda _: [out, losses],
        )


def _adds_halves_with(mask: nk.Capability) -> bool:
    """Whether `mask` alone holds a `float16` addition kernel on this CPU."""
    halves = nk.zeros((1,), dtype="float16")
    try:
        nk.add(halves, halves, capabilities=mask)
    except nk.MissingKernelError:
        return False
    return True


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not _adds_halves_with(nk.Capability.NEONHALF), reason="no NEONHALF float16 addition")
def test_each_conversions_use_only_allowed_capabilities():
    """A mask with `float16` arithmetic but no conversion kernel fails the converted call."""
    mask = nk.Capability.NEONHALF
    halves = np.ones(8, dtype=np.float16)
    integers = np.ones(8, dtype=np.int32)
    for call in (
        lambda: nk.add(integers, integers, out_dtype="float16", capabilities=mask),
        lambda: nk.add(integers, 1, out_dtype="float16", capabilities=mask),
        lambda: nk.multiply(integers, integers, out_dtype="float16", capabilities=mask),
        lambda: nk.multiply(integers, 1, out_dtype="float16", capabilities=mask),
        lambda: nk.add(halves, halves, out=np.empty(8, dtype=np.int32), out_dtype="float16", capabilities=mask),
        lambda: nk.add(halves, 1, out=np.empty(8, dtype=np.int32), out_dtype="float16", capabilities=mask),
        lambda: nk.multiply(halves, halves, out=np.empty(8, dtype=np.int32), out_dtype="float16", capabilities=mask),
        lambda: nk.multiply(halves, 1, out=np.empty(8, dtype=np.int32), out_dtype="float16", capabilities=mask),
    ):
        with pytest.raises(nk.MissingKernelError):
            call()
