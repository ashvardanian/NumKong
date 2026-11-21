#!/usr/bin/env python3
"""Test reductions: nk.moments, nk.sum, nk.min, nk.max, nk.argmin, nk.argmax, nk.norm.

Covers: float64, float32, float16, int32.
Baselines: high-precision Decimal summation, NumPy reductions.
Matches C++ suite: test/reduce.cpp.
Run: python -m pytest test/reduce.py

File: test/reduce.py
Author: Ash Vardanian
Date: December 28, 2025
"""

import math
import platform
from collections.abc import Callable
from functools import partial

import pytest
from base import (
    ALGEBRAIC_DTYPES,
    ALGEBRAIC_NDIMS,
    NUMKONG_ATOL,
    NUMKONG_RTOL,
    GPU,
    SETTINGS,
    assert_allclose,
    make_nk,
    make_random,
    numpy_available,
    precise_decimal,
    requires_cuda_or_rocm,
    tolerances_for_dtype,
)

import numkong as nk


if numpy_available:
    import numpy as np


def baseline_moments(a, dtype=None):
    """Reference moments: (sum, sum_of_squares) at f64 precision."""
    arr = np.asarray(a).astype(np.float64)
    return (np.sum(arr), np.sum(arr**2))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_moments_float64_retains_small_float16_contributions():
    """Match float64 sums without widening the input buffer."""
    tiny = np.nextafter(np.float16(np.finfo(np.float16).tiny), np.float16(0))
    values = np.full((128, 128), tiny, dtype=np.float16)
    values[0, 0] = 1
    reference = values.astype(np.float64)
    assert nk.moments(values, accumulator_dtype="float64") == (reference.sum(), (reference**2).sum())
    assert nk.Tensor(values).moments(accumulator_dtype="float64") == (reference.sum(), (reference**2).sum())
    assert nk.moments(values, accumulator_dtype=None) == nk.moments(values)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_moments_float64_keeps_dtype_and_shape_for_axis_views():
    """Return double tensors for explicit axes over a reversed half view."""
    values = (np.arange(60, dtype=np.float16).reshape(3, 4, 5) - 17) * np.float16(0.125)
    view = values[:, ::-1, ::2]
    reference = view.astype(np.float64)
    sums, squares = nk.moments(view, axis=(0, 1), keepdims=True, accumulator_dtype="float64")
    for actual, expected in (
        (sums, reference.sum(axis=(0, 1), keepdims=True)),
        (squares, (reference**2).sum(axis=(0, 1), keepdims=True)),
    ):
        assert np.asarray(actual).dtype == np.float64
        np.testing.assert_array_equal(np.asarray(actual), expected)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_moments_float64_rejects_unsupported_input_and_options():
    """Keep the opt-in restricted to half input and the moments API."""
    with pytest.raises(ValueError, match="only for float16"):
        nk.moments(np.zeros(3, dtype=np.float32), accumulator_dtype="float64")
    with pytest.raises(ValueError, match="accumulator_dtype='float64'"):
        nk.moments(np.zeros(3, dtype=np.float16), accumulator_dtype="float32")
    with pytest.raises(TypeError, match="accumulator_dtype"):
        nk.sum(np.zeros(3, dtype=np.float16), accumulator_dtype="float64")


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_moments_float64_widens_only_with_allowed_capabilities():
    """A mask of another architecture leaves no widening kernel, as in the default mode."""
    foreign = nk.Capability.NEON if platform.machine().startswith("riscv") else nk.Capability.RVV
    values = np.ones(8, dtype=np.float16)
    with pytest.raises(nk.MissingKernelError):
        nk.moments(values, accumulator_dtype="float64", capabilities=foreign)
    assert nk.moments(values, accumulator_dtype="float64", capabilities=nk.Capability.SERIAL) == (8.0, 8.0)


def baseline_sum(a, dtype=None):
    """Reference sum."""
    return np.sum(np.asarray(a))


def baseline_min(a, dtype=None):
    """Reference min."""
    return np.min(np.asarray(a))


def baseline_max(a, dtype=None):
    """Reference max."""
    return np.max(np.asarray(a))


def baseline_argmin(a, dtype=None):
    """Reference argmin."""
    return np.argmin(np.asarray(a))


def baseline_argmax(a, dtype=None):
    """Reference argmax."""
    return np.argmax(np.asarray(a))


def baseline_norm(a, dtype=None):
    """Reference L2 norm at f64 precision."""
    return np.linalg.norm(np.asarray(a).astype(np.float64))


def precise_sum(a, dtype=None):
    """High-precision sum via Decimal."""
    with precise_decimal(dtype) as (upcast, _sqrt, _ln):
        return float(sum(upcast(x) for x in a))


def precise_min(a, dtype=None):
    """Smallest value of `a` compared as Python floats."""
    return float(min(float(x) for x in a))


def precise_max(a, dtype=None):
    """Largest value of `a` compared as Python floats."""
    return float(max(float(x) for x in a))


def precise_argmin(a, dtype=None):
    """Index of the first smallest value of `a`, compared as Python floats."""
    values = [float(x) for x in a]
    return values.index(min(values))


def precise_argmax(a, dtype=None):
    """Index of the first largest value of `a`, compared as Python floats."""
    values = [float(x) for x in a]
    return values.index(max(values))


def precise_norm(a, dtype=None):
    """High-precision L2 norm via Decimal."""
    with precise_decimal(dtype) as (upcast, sqrt, _ln):
        return float(sqrt(sum(upcast(x) ** 2 for x in a)))


KERNELS_REDUCE: dict[str, tuple[Callable | None, Callable, Callable | None]] = {
    "moments": (baseline_moments, nk.moments, None),
    "minmax": (
        lambda a: (np.asarray(a).min(), np.asarray(a).argmin(), np.asarray(a).max(), np.asarray(a).argmax()),
        nk.minmax,
        None,
    ),
    "sum": (baseline_sum, nk.sum, precise_sum),
    "min": (baseline_min, nk.min, precise_min),
    "max": (baseline_max, nk.max, precise_max),
    "argmin": (baseline_argmin, nk.argmin, precise_argmin),
    "argmax": (baseline_argmax, nk.argmax, precise_argmax),
    "norm": (baseline_norm, nk.norm, precise_norm),
}


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(
    "dtype", [pytest.param("float64", id="f64"), pytest.param("float32", id="f32"), pytest.param("float16", id="f16")]
)
@pytest.mark.parametrize("ndim", SETTINGS.dims)
def test_moments_match_numpy_sums(capabilities, ndim: int, dtype: str, np_rng: np.random.Generator):
    """Test nk.moments() against NumPy sum and sum-of-squares."""
    np_arr, _ = make_random((ndim), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)

    baseline_kernel, simd_kernel, _ = KERNELS_REDUCE["moments"]
    nk_sum, nk_sum_sq = simd_kernel(nk_arr, capabilities=capabilities)

    expected_sum, expected_sum_sq = baseline_kernel(np_arr)
    atol, rtol = tolerances_for_dtype(dtype)
    assert_allclose(nk_sum, expected_sum, rtol=rtol, atol=atol)
    assert_allclose(nk_sum_sq, expected_sum_sq, rtol=rtol, atol=atol)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(
    "dtype", [pytest.param("float64", id="f64"), pytest.param("float32", id="f32"), pytest.param("float16", id="f16")]
)
@pytest.mark.parametrize("ndim", SETTINGS.dims)
def test_minmax_matches_numpy(capabilities, ndim: int, dtype: str, np_rng: np.random.Generator):
    """Test nk.minmax() against NumPy min/argmin/max/argmax."""
    np_arr, _ = make_random((ndim), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)

    baseline_kernel, simd_kernel, _ = KERNELS_REDUCE["minmax"]
    nk_min, nk_argmin, nk_max, nk_argmax = simd_kernel(nk_arr, capabilities=capabilities)

    ref_min, ref_argmin, ref_max, ref_argmax = baseline_kernel(np_arr)
    atol, rtol = tolerances_for_dtype(dtype)
    assert_allclose(nk_min, ref_min, rtol=rtol, atol=atol)
    assert int(nk_argmin) == ref_argmin
    assert_allclose(nk_max, ref_max, rtol=rtol, atol=atol)
    assert int(nk_argmax) == ref_argmax


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_cuda_or_rocm
def test_moments_and_minmax_on_a_gpu_fill_out_as_the_cpu_returns(np_rng: np.random.Generator):
    """A GPU reduces a whole Tensor into 0-D `out=` Tensors, matching the CPU's scalars, and refuses an axis."""
    source = nk.Tensor(np_rng.standard_normal((7, 33)).astype(np.float32))
    device = source.copy(capabilities=GPU)
    sums = tuple(nk.zeros((), dtype="f64").copy(capabilities=GPU) for _ in range(2))
    extremes = tuple(nk.zeros((), dtype=dtype).copy(capabilities=GPU) for dtype in ("float32", "uint64") * 2)
    assert nk.moments(device, out=sums, capabilities=GPU) == sums
    assert device.minmax(out=extremes, capabilities=GPU) == extremes
    nk.stream_synchronize(GPU)
    assert_allclose([np.asarray(total).item() for total in sums], source.moments(), rtol=1e-6, atol=1e-6)
    assert [np.asarray(extreme).item() for extreme in extremes] == list(source.minmax())
    with pytest.raises(ValueError, match="reduces every element"):
        device.moments(axis=0, out=sums, capabilities=GPU)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float64", id="f64"),
        pytest.param("float32", id="f32"),
        pytest.param("float16", id="f16"),
    ],
)
@pytest.mark.parametrize("ndim", [1, 7, 16, 97])
def test_minmax_of_all_nans_is_none(capabilities, ndim: int, dtype: str):
    """All-NaN input returns None from minmax."""
    np_arr = np.full(ndim, np.nan, dtype=dtype)
    nk_arr = make_nk(np_arr, dtype)
    assert nk.minmax(nk_arr, capabilities=capabilities) is None


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float64", id="f64"),
        pytest.param("float32", id="f32"),
        pytest.param("float16", id="f16"),
    ],
)
def test_minmax_skips_nans(capabilities, dtype: str):
    """Mixed NaN + valid values returns correct min/max."""
    np_arr = np.array([np.nan, 3.0, np.nan, 1.0, np.nan, 5.0, np.nan], dtype=dtype)
    nk_arr = make_nk(np_arr, dtype)
    result = nk.minmax(nk_arr, capabilities=capabilities)
    assert result is not None
    nk_min, nk_argmin, nk_max, nk_argmax = result
    assert float(nk_min) == pytest.approx(1.0, abs=0.1)
    assert int(nk_argmin) == 3
    assert float(nk_max) == pytest.approx(5.0, abs=0.1)
    assert int(nk_argmax) == 5


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float64", id="f64"),
        pytest.param("float32", id="f32"),
        pytest.param("float16", id="f16"),
    ],
)
@pytest.mark.parametrize("ndim", [1, 7, 16, 97])
def test_min_max_and_their_indices_of_all_nans_are_none(capabilities, ndim: int, dtype: str):
    """All-NaN input returns None from min, max, argmin, argmax."""
    np_arr = np.full(ndim, np.nan, dtype=dtype)
    nk_arr = make_nk(np_arr, dtype)
    assert nk.min(nk_arr, capabilities=capabilities) is None
    assert nk.max(nk_arr, capabilities=capabilities) is None
    assert nk.argmin(nk_arr, capabilities=capabilities) is None
    assert nk.argmax(nk_arr, capabilities=capabilities) is None


@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float64", id="f64"),
        pytest.param("float32", id="f32"),
        pytest.param("float16", id="f16"),
    ],
)
@pytest.mark.parametrize("ndim", SETTINGS.dims)
@pytest.mark.parametrize("metric", ["sum", "min", "max", "norm", "argmin", "argmax"])
def test_module_reductions_match_numpy(capabilities, ndim: int, dtype: str, metric: str, np_rng: np.random.Generator):
    """Test scalar reductions via KERNELS_REDUCE lookup."""
    raw, baseline = make_random((ndim,), dtype, np_rng)
    nk_arr = make_nk(raw, dtype) if numpy_available else raw

    baseline_kernel, simd_kernel, precise_kernel = KERNELS_REDUCE[metric]
    accurate = (precise_kernel or baseline_kernel)(baseline, dtype=dtype)
    result = simd_kernel(nk_arr, capabilities=capabilities)

    if metric in ("argmin", "argmax"):
        assert result == accurate
    else:
        assert_allclose(result, accurate, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("dtype", [pytest.param("float64", id="f64"), pytest.param("float32", id="f32")])
@pytest.mark.parametrize(("shape", "axis"), [((5, 7), 0), ((5, 7), 1), ((3, 4, 5), 0), ((3, 4, 5), 1), ((3, 4, 5), 2)])
def test_sum_along_an_axis_matches_numpy(
    capabilities, shape: tuple, axis: int, dtype: str, np_rng: np.random.Generator
):
    """sum(axis=) on 2D and 3D tensors vs NumPy."""
    atol, rtol = tolerances_for_dtype(dtype)
    np_arr, _ = make_random(shape, dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)
    result = np.asarray(nk_arr.sum(axis=axis, capabilities=capabilities))
    expected = np_arr.astype(np.float64).sum(axis=axis)
    assert_allclose(result, expected, rtol=rtol, atol=atol)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", [pytest.param("float64", id="f64"), pytest.param("float32", id="f32")])
def test_sum_along_an_axis_writes_out(capabilities, dtype: str, np_rng: np.random.Generator):
    """sum(axis=, out=) writes into a pre-allocated tensor, returns it, and rejects a shape mismatch."""
    atol, rtol = tolerances_for_dtype(dtype)
    np_arr, _ = make_random((5, 7), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)
    out = nk.zeros((7,), dtype="f64")
    ret = nk_arr.sum(axis=0, out=out, capabilities=capabilities)
    assert np.asarray(ret).ctypes.data == np.asarray(out).ctypes.data
    assert_allclose(np.asarray(out), np_arr.astype(np.float64).sum(axis=0), rtol=rtol, atol=atol)
    # out= shape mismatch raises
    with pytest.raises(ValueError, match="out shape mismatch"):
        nk_arr.sum(axis=0, out=nk.zeros((999,), dtype="f64"), capabilities=capabilities)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float64", id="f64"),
        pytest.param("float32", id="f32"),
    ],
)
@pytest.mark.parametrize("axis", [0, 1])
def test_min_max_along_an_axis_match_numpy(capabilities, axis: int, dtype: str, np_rng: np.random.Generator):
    """min/max(axis=) on 2D tensors vs NumPy, including out= path."""
    np_arr, _ = make_random((6, 8), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)
    atol, rtol = tolerances_for_dtype(dtype)
    result_min = np.asarray(nk_arr.min(axis=axis, capabilities=capabilities))
    result_max = np.asarray(nk_arr.max(axis=axis, capabilities=capabilities))
    assert_allclose(result_min, np_arr.min(axis=axis), rtol=rtol, atol=atol)
    assert_allclose(result_max, np_arr.max(axis=axis), rtol=rtol, atol=atol)
    # out= must match the allocated result
    out_min = nk.zeros(result_min.shape, dtype=nk_arr.dtype)
    out_max = nk.zeros(result_max.shape, dtype=nk_arr.dtype)
    nk_arr.min(axis=axis, out=out_min, capabilities=capabilities)
    nk_arr.max(axis=axis, out=out_max, capabilities=capabilities)
    assert_allclose(np.asarray(out_min), result_min, rtol=rtol, atol=atol)
    assert_allclose(np.asarray(out_max), result_max, rtol=rtol, atol=atol)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float64", id="f64"),
        pytest.param("float32", id="f32"),
    ],
)
@pytest.mark.parametrize("axis", [0, 1])
def test_argmin_argmax_along_an_axis_match_numpy(capabilities, axis: int, dtype: str, np_rng: np.random.Generator):
    """argmin/argmax(axis=) on 2D tensors vs NumPy."""
    np_arr, _ = make_random((6, 8), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)
    nk_argmin = np.asarray(nk_arr.argmin(axis=axis, capabilities=capabilities))
    nk_argmax = np.asarray(nk_arr.argmax(axis=axis, capabilities=capabilities))
    np.testing.assert_array_equal(nk_argmin, np_arr.argmin(axis=axis))
    np.testing.assert_array_equal(nk_argmax, np_arr.argmax(axis=axis))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float64", id="f64"),
        pytest.param("float32", id="f32"),
    ],
)
@pytest.mark.parametrize("axis", [0, 1])
def test_norm_along_an_axis_matches_numpy(capabilities, axis: int, dtype: str, np_rng: np.random.Generator):
    """norm(axis=) vs np.linalg.norm(x, axis=), including out= path."""
    atol, rtol = tolerances_for_dtype(dtype)
    np_arr, _ = make_random((5, 7), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)
    result = np.asarray(nk_arr.norm(axis=axis, capabilities=capabilities))
    expected = np.linalg.norm(np_arr.astype(np.float64), axis=axis)
    assert_allclose(result, expected, rtol=rtol, atol=atol)
    # out= must match the allocated result
    out = nk.zeros(result.shape, dtype="f64")
    nk_arr.norm(axis=axis, out=out, capabilities=capabilities)
    assert_allclose(np.asarray(out), result, rtol=rtol, atol=atol)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float64", id="f64"),
        pytest.param("float32", id="f32"),
    ],
)
@pytest.mark.parametrize("op", ["sum", "min", "max", "norm"])
@pytest.mark.parametrize("axis", [0, 1])
def test_keepdims_keeps_the_reduced_axis(capabilities, op: str, axis: int, dtype: str, np_rng: np.random.Generator):
    """keepdims=True preserves rank with size-1 at reduced axis."""
    np_arr, _ = make_random((4, 5), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)
    expected_shape = list(np_arr.shape)
    expected_shape[axis] = 1
    result = getattr(nk_arr, op)(axis=axis, keepdims=True, capabilities=capabilities)
    assert result.ndim == 2, f"{op} keepdims ndim"
    assert list(result.shape) == expected_shape, f"{op} keepdims shape"


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
def test_module_reductions_take_an_axis(capabilities, np_rng: np.random.Generator):
    """nk.sum(a, axis=0), nk.min(a, axis=1), etc."""
    np_arr, _ = make_random((4, 5), "float64", np_rng)
    nk_arr = make_nk(np_arr, "float64")
    assert_allclose(np.asarray(nk.sum(nk_arr, axis=0, capabilities=capabilities)), np_arr.sum(axis=0))
    assert_allclose(np.asarray(nk.min(nk_arr, axis=1, capabilities=capabilities)), np_arr.min(axis=1))
    assert_allclose(np.asarray(nk.max(nk_arr, axis=0, capabilities=capabilities)), np_arr.max(axis=0))
    nk_argmin = np.asarray(nk.argmin(nk_arr, axis=1, capabilities=capabilities))
    nk_argmax = np.asarray(nk.argmax(nk_arr, axis=0, capabilities=capabilities))
    np.testing.assert_array_equal(nk_argmin, np_arr.argmin(axis=1))
    np.testing.assert_array_equal(nk_argmax, np_arr.argmax(axis=0))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
def test_negative_axes_count_from_the_end(capabilities, np_rng: np.random.Generator):
    """axis=-1 on 2D and axis=-2 on 3D reduce the correct dimension."""
    # 2D, axis=-1
    np_arr, _ = make_random((3, 4), "float64", np_rng)
    nk_arr = make_nk(np_arr, "float64")
    result = np.asarray(nk_arr.sum(axis=-1, capabilities=capabilities))
    expected = np_arr.sum(axis=-1)
    assert_allclose(result, expected)
    # 3D, axis=-2
    np_arr3, _ = make_random((2, 3, 4), "float64", np_rng)
    nk_arr3 = make_nk(np_arr3, "float64")
    result3 = np.asarray(nk_arr3.sum(axis=-2, capabilities=capabilities))
    expected3 = np_arr3.sum(axis=-2)
    assert_allclose(result3, expected3)


def test_out_of_range_axes_raise():
    """axis out of range raises ValueError."""
    nk_arr = nk.zeros((3, 4), dtype="f64")
    with pytest.raises(ValueError, match="axis.*out of range"):
        nk_arr.sum(axis=2)
    with pytest.raises(ValueError, match="axis.*out of range"):
        nk_arr.sum(axis=-3)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("axis", [0, 1])
def test_int32_reductions_along_an_axis_match_numpy(capabilities, axis: int):
    """sum/min/max/argmin/argmax along axis on int32 tensors."""
    np_arr = np.array([[10, 3, 7], [1, 8, 5], [4, 9, 2]], dtype=np.int32)
    nk_arr = make_nk(np_arr, "int32")
    nk_sum = np.asarray(nk_arr.sum(axis=axis, capabilities=capabilities))
    nk_min = np.asarray(nk_arr.min(axis=axis, capabilities=capabilities))
    nk_max = np.asarray(nk_arr.max(axis=axis, capabilities=capabilities))
    nk_argmin = np.asarray(nk_arr.argmin(axis=axis, capabilities=capabilities))
    nk_argmax = np.asarray(nk_arr.argmax(axis=axis, capabilities=capabilities))
    assert_allclose(nk_sum, np_arr.astype(np.float64).sum(axis=axis))
    np.testing.assert_array_equal(nk_min, np_arr.min(axis=axis))
    np.testing.assert_array_equal(nk_max, np_arr.max(axis=axis))
    np.testing.assert_array_equal(nk_argmin, np_arr.argmin(axis=axis))
    np.testing.assert_array_equal(nk_argmax, np_arr.argmax(axis=axis))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("axis", [0, 1])
def test_int32_norm_takes_the_square_root(capabilities, axis: int):
    """norm(axis=) on int32 must include sqrt (the fix norm_slice was made for)."""
    np_arr = np.array([[3, 4], [5, 12]], dtype=np.int32)
    nk_arr = make_nk(np_arr, "int32")
    result = np.asarray(nk_arr.norm(axis=axis, capabilities=capabilities))
    expected = np.linalg.norm(np_arr.astype(np.float64), axis=axis)
    assert_allclose(result, expected)


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_sum_of_ones_is_the_count(capabilities, ndim: int, dtype: str):
    """sum(ones(n)) ~ n."""
    ones_tensor = nk.ones((ndim,), dtype=dtype)
    result = ones_tensor.sum(capabilities=capabilities)
    assert abs(result - ndim) < 0.1 + 0.1 * ndim


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_norm_of_ones_is_the_root_of_the_count(capabilities, ndim: int, dtype: str):
    """norm(ones(n)) ~ sqrt(n)."""
    ones_tensor = nk.ones((ndim,), dtype=dtype)
    result = nk.norm(ones_tensor, capabilities=capabilities)
    expected = math.sqrt(ndim)
    assert abs(result - expected) < 0.1 + 0.1 * expected


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_min_and_max_of_a_constant_are_the_constant(capabilities, ndim: int, dtype: str):
    """min(full(c)) = max(full(c)) = c."""
    fill_value = 3.14
    constant_tensor = nk.full((ndim,), fill_value, dtype=dtype)
    assert abs(constant_tensor.min(capabilities=capabilities) - fill_value) < 0.01
    assert abs(constant_tensor.max(capabilities=capabilities) - fill_value) < 0.01


@pytest.mark.parametrize("dtype", ALGEBRAIC_DTYPES)
@pytest.mark.parametrize("ndim", ALGEBRAIC_NDIMS)
def test_argmin_argmax_of_a_constant_are_in_range(capabilities, ndim: int, dtype: str):
    """For a constant tensor, argmin and argmax return valid indices in [0, n)."""
    constant_tensor = nk.full((ndim,), 2.0, dtype=dtype)
    assert 0 <= constant_tensor.argmin(capabilities=capabilities) < ndim
    assert 0 <= constant_tensor.argmax(capabilities=capabilities) < ndim


# region Multi-axis reductions


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(
    "dtype",
    [pytest.param("float64", id="f64"), pytest.param("float32", id="f32")],
)
@pytest.mark.parametrize("axes", [(0, 1), (1, 2), (0, 2), (0, 1, 2)])
def test_sum_over_several_axes_matches_numpy(capabilities, axes: tuple, dtype: str, np_rng: np.random.Generator):
    """sum(axis=tuple) on 3D tensor vs NumPy."""
    atol, rtol = tolerances_for_dtype(dtype)
    np_arr, _ = make_random((3, 4, 5), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)
    result = np.asarray(nk_arr.sum(axis=axes, capabilities=capabilities))
    expected = np_arr.astype(np.float64).sum(axis=axes)
    assert_allclose(result, expected, rtol=rtol, atol=atol)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(
    "dtype",
    [pytest.param("float64", id="f64"), pytest.param("float32", id="f32")],
)
@pytest.mark.parametrize("axes", [(0, 1), (1, 2), (0, 2)])
def test_min_max_over_several_axes_match_numpy(capabilities, axes: tuple, dtype: str, np_rng: np.random.Generator):
    """min/max(axis=tuple) on 3D tensor vs NumPy."""
    atol, rtol = tolerances_for_dtype(dtype)
    np_arr, _ = make_random((3, 4, 5), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)
    nk_min = np.asarray(nk_arr.min(axis=axes, capabilities=capabilities))
    nk_max = np.asarray(nk_arr.max(axis=axes, capabilities=capabilities))
    assert_allclose(nk_min, np_arr.min(axis=axes), rtol=rtol, atol=atol)
    assert_allclose(nk_max, np_arr.max(axis=axes), rtol=rtol, atol=atol)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize(
    "dtype",
    [pytest.param("float64", id="f64"), pytest.param("float32", id="f32")],
)
@pytest.mark.parametrize("axes", [(0, 1), (1, 2), (0, 2)])
def test_norm_over_several_axes_matches_numpy(capabilities, axes: tuple, dtype: str, np_rng: np.random.Generator):
    """norm(axis=tuple) vs manual sqrt(sum(x**2, axis=axes))."""
    atol, rtol = tolerances_for_dtype(dtype)
    np_arr, _ = make_random((3, 4, 5), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)
    result = np.asarray(nk_arr.norm(axis=axes, capabilities=capabilities))
    expected = np.sqrt(np.sum(np_arr.astype(np.float64) ** 2, axis=axes))
    assert_allclose(result, expected, rtol=rtol, atol=atol)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("axes", [(0, 2), (0, 1), (1, 2), (0, 1, 2)])
def test_keepdims_keeps_every_reduced_axis(capabilities, axes: tuple, np_rng: np.random.Generator):
    """keepdims=True preserves rank with size-1 at each reduced axis."""
    np_arr, _ = make_random((3, 4, 5), "float64", np_rng)
    nk_arr = make_nk(np_arr, "float64")
    result = nk_arr.sum(axis=axes, keepdims=True, capabilities=capabilities)
    expected = np_arr.sum(axis=axes, keepdims=True)
    assert result.shape == expected.shape, f"axes={axes}: {result.shape} != {expected.shape}"
    assert_allclose(np.asarray(result), expected)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_negative_axes_in_a_tuple_count_from_the_end(capabilities, np_rng: np.random.Generator):
    """Negative indices in axis tuple are normalized correctly."""
    np_arr, _ = make_random((3, 4, 5), "float64", np_rng)
    nk_arr = make_nk(np_arr, "float64")
    result = np.asarray(nk_arr.sum(axis=(-1, 0), capabilities=capabilities))
    expected = np_arr.sum(axis=(0, 2))  # -1 -> 2, sorted -> (0, 2)
    assert_allclose(result, expected)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_a_one_axis_tuple_reduces_like_the_axis(capabilities, np_rng: np.random.Generator):
    """axis=(1,) reduces within tolerance of axis=1."""
    np_arr, _ = make_random((3, 4, 5), "float64", np_rng)
    nk_arr = make_nk(np_arr, "float64")
    result_tuple = np.asarray(nk_arr.sum(axis=(1,), capabilities=capabilities))
    result_int = np.asarray(nk_arr.sum(axis=1, capabilities=capabilities))
    assert_allclose(result_tuple, result_int)


def test_malformed_axis_tuples_raise():
    """Error cases for multi-axis reductions."""
    nk_arr = nk.zeros((3, 4, 5), dtype="f64")

    # Duplicate axes
    with pytest.raises(ValueError, match="duplicate"):
        nk_arr.sum(axis=(1, 1))

    # Out of range
    with pytest.raises(ValueError, match="out of range"):
        nk_arr.sum(axis=(0, 5))

    # Empty tuple
    with pytest.raises(ValueError, match="empty"):
        nk_arr.sum(axis=())

    # argmin/argmax reject tuple axis
    with pytest.raises(TypeError):
        nk_arr.argmin(axis=(0, 1))
    with pytest.raises(TypeError):
        nk_arr.argmax(axis=(0, 1))

    # Non-int in tuple
    with pytest.raises(TypeError):
        nk_arr.sum(axis=(0, 1.5))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_module_sum_takes_an_axis_tuple(capabilities, np_rng: np.random.Generator):
    """Module-level nk.sum(arr, axis=tuple) works for buffer-protocol inputs."""
    np_arr, _ = make_random((3, 4, 5), "float64", np_rng)
    result = np.asarray(nk.sum(np_arr, axis=(0, 2), capabilities=capabilities))
    expected = np_arr.sum(axis=(0, 2))
    assert_allclose(result, expected)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    ("dtype", "result_dtype"), [("uint8", "uint64"), ("float16", "float32"), ("float32", "float64")]
)
@pytest.mark.parametrize(("shape", "axes", "keepdims"), [((5, 7, 3), (0, 1), False), ((2, 5, 7, 9), (0, 1, 2), True)])
def test_moments_along_axes_matches_numpy(dtype, result_dtype, shape, axes, keepdims, np_rng):
    """Reduce interleaved channels into two tensors of per-channel moments."""
    pixels = np_rng.integers(0, 16, size=shape).astype(dtype)
    sums, squares = nk.moments(pixels, axis=axes, keepdims=keepdims)
    wide = pixels.astype(result_dtype)
    for actual, expected in (
        (sums, wide.sum(axis=axes, keepdims=keepdims)),
        (squares, (wide * wide).sum(axis=axes, keepdims=keepdims)),
    ):
        assert isinstance(actual, nk.Tensor)
        actual_array = np.asarray(actual)
        assert actual_array.dtype == expected.dtype
        if dtype == "uint8":
            np.testing.assert_array_equal(actual_array, expected)
        else:
            assert_allclose(actual_array, expected)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("axis", [1, (-1, 0)])
def test_moments_with_strided_input(axis):
    """Accept signed input and negative strides, with distinct sum and square dtypes."""
    values = np.arange(-30, 30, dtype=np.int16).reshape(3, 4, 5)
    tensor = nk.Tensor(values)
    view, tensor_view = values[:, ::-1, ::2], tensor[:, ::-1, ::2]
    expected_sum = view.sum(axis=axis, dtype=np.int64)
    expected_squares = (view.astype(np.int64) ** 2).sum(axis=axis, dtype=np.uint64)
    for result in (
        nk.moments(view, axis=axis),
        tensor_view.moments(axis=axis),
    ):
        sums, squares = map(np.asarray, result)
        assert sums.dtype == expected_sum.dtype
        assert squares.dtype == expected_squares.dtype
        np.testing.assert_array_equal(sums, expected_sum)
        np.testing.assert_array_equal(squares, expected_squares)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(("shape", "axis", "out_shape"), [((0, 4, 3), (0, 1), (3,)), ((2, 0, 3), (0, 2), (0,))])
def test_moments_empty_axis(shape, axis, out_shape):
    """Empty reductions produce zero moments with the unreduced shape."""
    sums, squares = nk.moments(np.empty(shape, dtype=np.float32), axis=axis)
    expected = np.zeros(out_shape, dtype=np.float64)
    assert_allclose(np.asarray(sums), expected, atol=0, rtol=0)
    assert_allclose(np.asarray(squares), expected, atol=0, rtol=0)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_moments_along_axes_write_out(np_rng: np.random.Generator):
    """out=(sums, squares) receives both moments and is returned."""
    pixels = np_rng.integers(0, 16, size=(5, 7, 3)).astype(np.uint8)
    out = (nk.zeros((3,), dtype="u64"), nk.zeros((3,), dtype="u64"))
    result = nk.moments(pixels, axis=(0, 1), out=out)
    assert result[0] is out[0]
    assert result[1] is out[1]
    wide = pixels.astype(np.uint64)
    np.testing.assert_array_equal(np.asarray(out[0]), wide.sum(axis=(0, 1)))
    np.testing.assert_array_equal(np.asarray(out[1]), (wide * wide).sum(axis=(0, 1)))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["uint8", "float32"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_minmax_along_an_axis_matches_numpy(dtype: str, axis: int, np_rng: np.random.Generator):
    """Extremes and their uint64 indices along one axis match NumPy."""
    values = np_rng.permutation(5 * 7 * 3).reshape(5, 7, 3).astype(dtype)
    mins, argmins, maxs, argmaxs = nk.minmax(values, axis)
    assert np.asarray(argmins).dtype == np.uint64
    np.testing.assert_array_equal(np.asarray(mins), values.min(axis=axis))
    np.testing.assert_array_equal(np.asarray(argmins), values.argmin(axis=axis))
    np.testing.assert_array_equal(np.asarray(maxs), values.max(axis=axis))
    np.testing.assert_array_equal(np.asarray(argmaxs), values.argmax(axis=axis))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_minmax_along_axes_keeps_dims(np_rng: np.random.Generator):
    """A tuple of axes with keepdims=True indexes elements within each flattened slice."""
    values = np_rng.permutation(5 * 7 * 3).reshape(5, 7, 3).astype(np.float32)
    flat = values.reshape(35, 3)
    expected = (flat.min(axis=0), flat.argmin(axis=0), flat.max(axis=0), flat.argmax(axis=0))
    for actual, wanted in zip(nk.Tensor(values).minmax(axis=(0, 1), keepdims=True), expected, strict=True):
        assert actual.shape == (1, 1, 3)
        np.testing.assert_array_equal(np.asarray(actual).reshape(3), wanted)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_minmax_along_axes_write_out(np_rng: np.random.Generator):
    """out=(mins, argmins, maxs, argmaxs) receives all four results and is returned."""
    values = np_rng.permutation(5 * 7 * 3).reshape(5, 7, 3).astype(np.float32)
    out = tuple(nk.zeros((3,), dtype=dtype) for dtype in ("float32", "uint64", "float32", "uint64"))
    result = nk.minmax(values, axis=(0, 1), out=out)
    assert all(actual is given for actual, given in zip(result, out, strict=True))
    np.testing.assert_array_equal(np.asarray(out[1]), values.reshape(35, 3).argmin(axis=0))
    np.testing.assert_array_equal(np.asarray(out[3]), values.reshape(35, 3).argmax(axis=0))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    ("reduction", "out_dtypes"),
    [
        pytest.param("moments", ("float64", "float64"), id="moments"),
        pytest.param("minmax", ("float32", "uint64", "float32", "uint64"), id="minmax"),
        pytest.param("sum", ("float64",), id="sum"),
        pytest.param("norm", ("float64",), id="norm"),
        pytest.param("min", ("float32",), id="min"),
        pytest.param("max", ("float32",), id="max"),
        pytest.param("argmin", ("int64",), id="argmin"),
        pytest.param("argmax", ("int64",), id="argmax"),
    ],
)
def test_reductions_of_every_element_write_out(capabilities, reduction, out_dtypes, np_rng: np.random.Generator):
    """Without an axis, `out` receives what the call returns without `out`, and refuses another shape."""
    matrix = np_rng.standard_normal((5, 7)).astype(np.float32)

    def assert_fills(reduce: Callable, shape: tuple[int, ...], **options) -> None:
        returned = reduce(capabilities=capabilities)
        out = tuple(nk.full(shape, 99, dtype=dtype) for dtype in out_dtypes)
        result = reduce(out=out if len(out) > 1 else out[0], capabilities=capabilities, **options)
        assert all(actual is given for actual, given in zip(result if len(out) > 1 else [result], out, strict=True))
        assert [np.asarray(given).item() for given in out] == list(returned if len(out) > 1 else [returned])

    for values in (matrix, np.array(2.5, dtype=np.float32)):
        # A Tensor reduces through its method, and any other buffer through the function
        for reduce in (partial(getattr(nk, reduction), values), getattr(nk.Tensor(values), reduction)):
            assert_fills(reduce, ())
            assert_fills(reduce, (1,) * values.ndim, keepdims=True)
            with pytest.raises(ValueError, match="out rank mismatch"):
                assert_fills(reduce, (1,))
    with pytest.raises(ValueError, match="out shape mismatch"):
        assert_fills(partial(getattr(nk, reduction), matrix), (1, 7), keepdims=True)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("reduction", ["moments", "minmax", "sum", "norm", "min", "max", "argmin", "argmax"])
def test_reductions_read_the_stored_bytes_as_dtype(reduction: str):
    """`dtype` reads a Tensor and a buffer as the Tensor of that dtype, and refuses one of another item size."""
    stored = np.arange(250, 266).astype(np.uint8).reshape(2, 8)
    function, method = partial(getattr(nk, reduction), stored), getattr(nk.Tensor(stored), reduction)
    for dtype in ("int8", "uint4"):
        reinterpreted = nk.Tensor(stored, dtype=dtype)
        assert function(dtype=dtype) == method(dtype=dtype) == getattr(reinterpreted, reduction)()
        assert getattr(reinterpreted, reduction)(dtype="uint8") == method()
    for reduce in (function, method):
        with pytest.raises(ValueError, match="itemsize"):
            reduce(dtype="float32")


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_minmax_along_an_axis_flags_all_nan_slices():
    """An all-NaN slice reports 2**64 - 1 as both indices, where the scalar form returns None."""
    values = np.array([[np.nan, np.nan], [np.nan, 1.0]], dtype=np.float32)
    mins, argmins, maxs, argmaxs = nk.minmax(values, axis=1)
    np.testing.assert_array_equal(np.asarray(argmins), [2**64 - 1, 1])
    np.testing.assert_array_equal(np.asarray(argmaxs), [2**64 - 1, 1])
    np.testing.assert_array_equal(np.asarray(mins), [np.inf, 1.0])
    np.testing.assert_array_equal(np.asarray(maxs), [-np.inf, 1.0])
    assert nk.minmax(values[0]) is None


# endregion Multi-axis reductions

# region N-D tensor contraction tests
#
# These test the stride-collapsing optimization paths: uniform-stride tail detection, recursive
# re-analysis, and axis-reduction fast paths on contiguous non-axis dims. Each case is validated
# against a flattened-then-reduced reference for global reductions, or against NumPy for axis
# reductions, to isolate the contraction logic from SIMD correctness.


def _nd_global_case(description, np_arr):
    """Verify global reduction on an N-D view matches a flat contiguous copy."""
    flat = np.ascontiguousarray(np_arr).reshape(-1)
    nk_sum, nk_sumsq = nk.moments(np_arr)
    ref_sum, ref_sumsq = nk.moments(nk.Tensor(flat))
    assert_allclose(nk_sum, ref_sum, err_msg=f"{description}: sum")
    assert_allclose(nk_sumsq, ref_sumsq, err_msg=f"{description}: sumsq")
    assert nk.min(np_arr) == nk.min(nk.Tensor(flat)), f"{description}: min mismatch"
    assert nk.max(np_arr) == nk.max(nk.Tensor(flat)), f"{description}: max mismatch"


def _nd_axis_case(description, np_arr, axis):
    """Verify axis reduction matches NumPy."""
    atol, rtol = tolerances_for_dtype(str(np_arr.dtype))
    nk_result = np.asarray(nk.sum(np_arr, axis=axis))
    np_result = np_arr.astype(np.float64).sum(axis=axis)
    assert_allclose(nk_result, np_result, atol=atol, rtol=rtol, err_msg=description)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["uint8", "float32"])
@pytest.mark.parametrize("shape", [(4, 64, 64, 3), (2, 3, 4, 5, 6), (8, 12, 16), (1, 1, 256)])
def test_contiguous_tensors_reduce_in_one_call(shape: tuple, dtype: str, np_rng: np.random.Generator):
    """Global reduction on contiguous N-D tensors: all dims should collapse into one kernel call."""
    np_dtype = np.dtype(dtype)
    arr = (
        np_rng.integers(0, 100, shape).astype(np_dtype)
        if np.issubdtype(np_dtype, np.integer)
        else np_rng.standard_normal(shape).astype(np_dtype)
    )
    _nd_global_case(f"contiguous {shape} {dtype}", arr)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["uint8", "float32"])
def test_uniformly_strided_views_reduce_globally(dtype: str, np_rng: np.random.Generator):
    """Global reduction on non-contiguous but uniformly-strided subviews."""
    np_dtype = np.dtype(dtype)

    # Channel subview: (H, W, C)[:, :, k] → uniform stride = C * itemsize
    base = (
        np_rng.integers(0, 100, (64, 64, 3)).astype(np_dtype)
        if np.issubdtype(np_dtype, np.integer)
        else np_rng.standard_normal((64, 64, 3)).astype(np_dtype)
    )
    _nd_global_case(f"channel subview {dtype}", base[:, :, 1])

    # Row skip: (H, W)[::2, :] → first dim breaks, second dim contiguous
    base2d = (
        np_rng.integers(0, 100, (128, 64)).astype(np_dtype)
        if np.issubdtype(np_dtype, np.integer)
        else np_rng.standard_normal((128, 64)).astype(np_dtype)
    )
    _nd_global_case(f"row skip {dtype}", base2d[::2, :])

    # Batch skip on 4-D: (B, H, W, C)[::2, :, :, :]
    base4d = (
        np_rng.integers(0, 100, (4, 32, 32, 3)).astype(np_dtype)
        if np.issubdtype(np_dtype, np.integer)
        else np_rng.standard_normal((4, 32, 32, 3)).astype(np_dtype)
    )
    _nd_global_case(f"batch skip {dtype}", base4d[::2, :, :, :])


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_reversed_views_reduce_globally(np_rng: np.random.Generator):
    """Global reduction on reversed (negative stride) views."""
    arr = np_rng.integers(0, 200, (512,), dtype=np.uint8)
    _nd_global_case("reversed 1D", arr[::-1])
    arr2d = np_rng.standard_normal((64, 32)).astype(np.float32)
    _nd_global_case("reversed last dim", arr2d[:, ::-1])


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("axis", [0, 1, 2, 3, -1])
def test_image_tensors_reduce_along_each_axis(axis, np_rng: np.random.Generator):
    """Axis reductions on contiguous 4-D image-like tensor."""
    arr = np_rng.standard_normal((4, 32, 32, 3)).astype(np.float32)
    _nd_axis_case(f"axis={axis} on (4,32,32,3)", arr, axis)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_subviews_reduce_along_an_axis(np_rng: np.random.Generator):
    """Axis reductions on non-contiguous subviews."""
    base = np_rng.standard_normal((8, 64, 64, 3)).astype(np.float32)
    # Skip every other batch → non-contiguous outer dim, contiguous inner dims
    sub = base[::2, :, :, :]
    _nd_axis_case("axis=0 on batch-skipped", sub, 0)
    _nd_axis_case("axis=-1 on batch-skipped", sub, -1)
    _nd_axis_case("axis=2 on batch-skipped", sub, 2)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_singleton_dimensions_collapse_in_reductions(np_rng: np.random.Generator):
    """Reduction through singleton dimensions (extent=1) that should collapse freely."""
    arr = np_rng.standard_normal((1, 64, 1, 64, 1)).astype(np.float32)
    _nd_global_case("singleton dims", arr)
    _nd_axis_case("singleton axis=1", arr, 1)
    _nd_axis_case("singleton axis=3", arr, 3)


# endregion N-D tensor contraction tests
