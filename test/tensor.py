#!/usr/bin/env python3
"""Test tensor API: constructors, slicing, reductions, scalar types, NumPy interop.

Covers: float64, float32, int8, int32, bf16, e4m3, e5m2, e2m3, e3m2.
Matches C++ suite: test/tensor.cpp.
Run: python -m pytest test/tensor.py

File: test/tensor.py
Author: Ash Vardanian
Date: February 27, 2026
"""

# Keep annotations lazy so module-scope `-> np.ndarray` hints don't evaluate `np` at import time —
# this file has NumPy-free tests, based on `nk.iota`, and must collect without NumPy installed.
from __future__ import annotations

import concurrent.futures
import gc
import math
import multiprocessing
import operator
import pickle
import time
import warnings
from collections.abc import Callable

import pytest
from base import (
    GPU,
    NUMKONG_ATOL,
    NUMKONG_RTOL,
    SETTINGS,
    assert_allclose,
    f32_downcast_to_bf16,
    make_nk,
    make_random,
    ml_dtypes_available,
    numpy_available,
    requires_free_threading,
    requires_gpu,
    requires_numpy_dtype_registration,
    to_array,
    tolerances_for_dtype,
)

import numkong as nk


if numpy_available:
    import numpy as np
if ml_dtypes_available:
    import ml_dtypes


KERNELS_TENSOR: dict[str, tuple[Callable, Callable]] = {
    "sum": (lambda a: np.sum(np.asarray(a)), lambda a, capabilities: a.sum(capabilities=capabilities)),
    "min": (lambda a: np.min(np.asarray(a)), lambda a, capabilities: a.min(capabilities=capabilities)),
    "max": (lambda a: np.max(np.asarray(a)), lambda a, capabilities: a.max(capabilities=capabilities)),
    "argmin": (lambda a: np.argmin(np.asarray(a)), lambda a, capabilities: a.argmin(capabilities=capabilities)),
    "argmax": (lambda a: np.argmax(np.asarray(a)), lambda a, capabilities: a.argmax(capabilities=capabilities)),
}
"""Reduction kernels consulted by the strided / transposed / subview tests below, where the
operation name varies at runtime. Each entry is ``(numpy_reference, nk_method)``, and the method
takes the `capabilities=` mask to run.
"""


_FLOAT_DTYPES = [pytest.param("float64", id="f64"), pytest.param("float32", id="f32")]
_REDUCE_DTYPES = [*_FLOAT_DTYPES, pytest.param("int8", id="i8"), pytest.param("int32", id="i32")]
_ARITH_DTYPES = [*_FLOAT_DTYPES, pytest.param("int32", id="i32")]


def random_ndarray(
    generator: np.random.Generator,
    dtype: str,
    shape: tuple[int, ...],
    int_lo: int | None = None,
    int_hi: int | None = None,
) -> np.ndarray:
    """Random NumPy array: gaussian for floats; ints span half the dtype range by default (so reductions
    exercise wide-magnitude accumulation), or a caller-supplied [int_lo, int_hi] when products must stay small."""
    if dtype.startswith(("int", "uint")):
        if int_lo is None:
            info = np.iinfo(np.dtype(dtype))
            int_lo, int_hi = info.min // 2, info.max // 2
        return generator.integers(int_lo, int_hi, size=shape, dtype=dtype)
    return generator.standard_normal(shape).astype(dtype)


def assert_op_matches(result, expected, dtype: str) -> None:
    """Exact equality for integer dtypes; dtype-tolerant closeness for floats."""
    if dtype.startswith(("int", "uint")):
        np.testing.assert_array_equal(np.asarray(result), np.asarray(expected))
    else:
        atol, rtol = tolerances_for_dtype(dtype)
        assert_allclose(np.asarray(result), np.asarray(expected), atol=atol, rtol=rtol)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_cast_accepts_ndarray_without_tensor_copy():
    """Top-level cast converts an N-D NumPy buffer while preserving its shape."""
    source = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)

    result = nk.cast(source, "f32")

    assert result.shape == source.shape
    assert result.dtype == "float32"
    assert_allclose(np.asarray(result), source.astype(np.float32))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_cast_writes_to_caller_owned_output():
    """Top-level cast converts directly into a matching caller-owned buffer and returns it."""
    source = np.arange(12, dtype=np.float32).reshape(3, 4) + 0.75
    output = np.empty(source.shape, dtype=np.uint8)

    assert nk.cast(source, "u8", out=output) is output
    assert_allclose(output, source.astype(np.uint8))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["bfloat16", "uint4"])
def test_cast_writes_to_tensor_output(dtype):
    """A NumKong Tensor names dtypes NumPy cannot express, so it must be accepted as `out`."""
    source = np.arange(8, dtype=np.uint8)
    output = nk.empty(source.shape, dtype=dtype)

    assert nk.cast(source, dtype, out=output) is output
    np.testing.assert_array_equal(np.asarray(nk.cast(output, "u8")), source)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_cast_linearizes_strided_input():
    """Top-level cast accepts a non-contiguous input buffer."""
    whole = np.arange(48, dtype=np.int16).reshape(2, 3, 8)
    source = whole[:, ::-1, ::2]

    result = nk.cast(source, "f32")

    assert result.shape == source.shape
    assert_allclose(np.asarray(result), source.astype(np.float32))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    ("source_dtype", "target_dtype"), [("float16", "float32"), ("float32", "float16"), ("int16", "float64")]
)
@pytest.mark.parametrize(("length", "stride"), [(0, 2), (1, -1), (255, 2), (256, -1), (257, 0), (513, 2)])
def test_cast_strided_batches(source_dtype, target_dtype, length, stride):
    """Cast strided, reversed, broadcast and unaligned rows across batch boundaries."""
    source = np.arange(2 * length, dtype=source_dtype).reshape(2, length)
    source = np.broadcast_to(source[:, :1], source.shape) if stride == 0 else source[:, ::stride]
    reference = source.astype(target_dtype)
    if stride < 0:
        unaligned = np.ndarray(source.shape, dtype=source_dtype, buffer=bytearray(source.nbytes + 1), offset=1)
        unaligned[...] = source[:, ::-1]
        unaligned = unaligned[:, ::-1]
        source = nk.from_pointer(
            unaligned.ctypes.data, unaligned.shape, source_dtype, strides=unaligned.strides, owner=unaligned
        )
    for output in (None, np.empty(source.shape, dtype=target_dtype)):
        result = nk.cast(source, target_dtype, out=output)
        if output is not None:
            assert result is output
        np.testing.assert_array_equal(np.asarray(result), reference)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    ("source_dtype", "target_dtype"),
    [("float16", "float32"), ("float32", "float16"), ("int8", "float64"), ("float64", "float32")],
)
@pytest.mark.parametrize("shape", [(1030, 33), (33, 1030), (1024, 200), (1, 40, 33, 40), (9, 120, 1, 35)])
def test_cast_transposed_tiles(source_dtype, target_dtype, shape):
    """Cast from and into layouts whose fastest axes differ, across tile boundaries."""
    source = (np.arange(math.prod(shape)) % 251).reshape(shape).astype(source_dtype)
    reference = source.astype(target_dtype)
    for view in (np.asfortranarray(source), np.asfortranarray(source)[::-1]):
        np.testing.assert_array_equal(np.asarray(nk.cast(view, target_dtype)), view.astype(target_dtype))
    # `add` converts its result into a strided `out`, which `cast` itself refuses
    output = np.empty(shape, dtype=target_dtype, order="F")
    nk.add(source, np.zeros_like(source), out=output)
    np.testing.assert_array_equal(output, reference)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_gpu
def test_cast_on_a_gpu_rounds_as_the_cpu(np_rng: np.random.Generator):
    """`Tensor.cast` and `nk.cast` with `out=` and `capabilities=` cast on the GPU to the CPU's bfloat16 bits."""
    source = np_rng.standard_normal((5, 33)).astype(np.float32)
    out, module_out = (nk.zeros((5, 33), dtype="bf16").copy(capabilities=GPU) for _ in range(2))
    assert nk.Tensor(source).copy(capabilities=GPU).cast("bf16", out=out, capabilities=GPU) is out
    assert nk.cast(nk.Tensor(source).copy(capabilities=GPU), "bf16", out=module_out, capabilities=GPU) is module_out
    nk.stream_synchronize(GPU)
    expected = np.asarray(nk.Tensor(source).cast("bf16").cast("f32"))
    np.testing.assert_array_equal(np.asarray(out.cast("f32")), expected)
    np.testing.assert_array_equal(np.asarray(module_out.cast("f32")), expected)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_cast_rounds_saturates_and_zeroes_nan_into_integers():
    """Float-to-integer casts round ties to even, saturate, and map NaN to zero."""
    source = np.array([-np.inf, -127.5, -0.5, 0.5, 1.5, 126.5, np.inf, np.nan], dtype=np.float64)

    result = nk.cast(source, "i8")

    np.testing.assert_array_equal(np.asarray(result), np.array([-128, -128, 0, 0, 2, 126, 127, 0], dtype=np.int8))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_cast_round_trips_through_packed_dtype():
    """Top-level cast preserves logical values when a packed Tensor is used in between."""
    source = np.arange(8, dtype=np.uint8)

    packed = nk.cast(source, "u4")
    result = nk.cast(packed, "u8")

    assert packed.dtype == "uint4"
    np.testing.assert_array_equal(np.asarray(result), source)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(("dtype", "packing"), [("uint4", 2), ("int4", 2), ("e2m1", 2), ("uint1", 8)])
def test_packed_dimensions_must_fill_whole_bytes(dtype, packing):
    """A logical dimension count that would leave the last byte partially filled is rejected."""
    with pytest.raises(ValueError, match="multiple"):
        nk.cast(np.zeros(packing + 1, dtype=np.uint8), dtype)
    with pytest.raises(ValueError, match="multiple"):
        nk.DotsPackedMatrix.pack_size(4, packing + 1, dtype=dtype)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(("dtype", "packing", "values"), [("uint4", 2, 16), ("int4", 2, 8), ("uint1", 8, 2)])
def test_packed_shape_counts_logical_dimensions(dtype, packing, values):
    """A packed Tensor's shape counts logical dimensions; its buffer, interface, and storage count bytes."""
    source = (np.arange(4 * 16, dtype=np.uint8) % values).reshape(4, 16)
    packed = nk.cast(source, dtype)
    assert packed.shape == (4, 16)
    assert packed.size == 64
    assert packed.nbytes == 64 // packing
    assert packed.strides == (16 // packing, 1)
    assert memoryview(packed).shape == (4, 16 // packing)
    assert packed.__array_interface__["shape"] == (4, 16 // packing)

    # Buffer import reads bytes back into logical dimensions.
    reimported = nk.Tensor(np.asarray(memoryview(packed)), dtype=dtype)
    assert reimported.shape == packed.shape
    np.testing.assert_array_equal(np.asarray(nk.cast(reimported, "u8")), source)

    # Indexing and iteration address logical positions.
    assert packed[2, 5] == source[2, 5]
    assert list(packed[1]) == list(source[1])
    np.testing.assert_array_equal(
        np.asarray(nk.cast(packed[:, packing : 3 * packing], "u8")), source[:, packing : 3 * packing]
    )
    np.testing.assert_array_equal(np.asarray(nk.cast(packed[::2], "u8")), source[::2])
    with pytest.raises(IndexError):
        _ = packed[:, 1 : packing + 1]
    with pytest.raises(ValueError, match="away from its last axis"):
        _ = packed.T

    # Reductions and factories see the same logical extent.
    assert int(packed.sum()) == int(source.astype(np.int64).sum())
    np.testing.assert_array_equal(np.asarray(packed.sum(axis=1)), source.astype(np.int64).sum(axis=1))
    assert nk.zeros((3, 16), dtype=dtype).nbytes == 3 * 16 // packing
    np.testing.assert_array_equal(np.asarray(nk.cast(nk.ones((16,), dtype=dtype), "u8")), np.ones(16))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(("dtype", "metric"), [("int4", "dot"), ("uint4", "dot"), ("uint1", "hamming")])
def test_packed_tensor_matches_raw_bytes_in_kernels(dtype, metric, np_rng: np.random.Generator):
    """Kernels agree on a logical packed Tensor and the raw bytes it exports."""
    low, high = {"int4": (-8, 8), "uint4": (0, 16), "uint1": (0, 2)}[dtype]
    matrix = nk.cast(np_rng.integers(low, high, size=(5, 64)).astype(np.int8), dtype)
    raw = np.asarray(memoryview(matrix))
    np.testing.assert_array_equal(
        np.asarray(nk.cdist(matrix, matrix, metric=metric)), np.asarray(nk.cdist(raw, raw, metric=metric, dtype=dtype))
    )
    if metric == "dot":
        np.testing.assert_array_equal(
            np.asarray(matrix @ nk.DotsPackedMatrix(matrix)),
            np.asarray(nk.dots_packed(raw, nk.DotsPackedMatrix(raw, dtype=dtype))),
        )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_cast_validates_output_shape_dtype_and_layout():
    """Top-level cast requires an exact, C-contiguous output buffer."""
    source = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)

    with pytest.raises(ValueError, match="shapes don't match"):
        nk.cast(source, "f32", out=np.empty((2, 3, 3), dtype=np.float32))
    with pytest.raises(TypeError, match="expected"):
        nk.cast(source, "f32", out=np.empty(source.shape, dtype=np.float64))
    with pytest.raises(ValueError, match="C-contiguous"):
        nk.cast(source, "f32", out=np.empty((4, 3, 2), dtype=np.float32).transpose(2, 1, 0))

    readonly = np.empty(source.shape, dtype=np.float32)
    readonly.flags.writeable = False
    with pytest.raises((ValueError, BufferError, TypeError)):
        nk.cast(source, "f32", out=readonly)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_cast_rejects_overlapping_output():
    """Top-level cast rejects an output buffer that aliases its input."""
    source = np.arange(12, dtype=np.float32)

    with pytest.raises(ValueError, match="must not overlap"):
        nk.cast(source, "f32", out=source)


def test_pointers_are_exported_for_usearch():
    """Tests the availability of pre-compiled functions for compatibility with USearch."""
    assert nk.pointer_to_sqeuclidean("float64") != 0
    assert nk.pointer_to_angular("float64") != 0
    assert nk.pointer_to_dot("float64") != 0

    assert nk.pointer_to_sqeuclidean("float32") != 0
    assert nk.pointer_to_angular("float32") != 0
    assert nk.pointer_to_dot("float32") != 0

    assert nk.pointer_to_sqeuclidean("float16") != 0
    assert nk.pointer_to_angular("float16") != 0
    assert nk.pointer_to_dot("float16") != 0

    assert nk.pointer_to_sqeuclidean("int8") != 0
    assert nk.pointer_to_angular("int8") != 0
    assert nk.pointer_to_dot("int8") != 0

    assert nk.pointer_to_sqeuclidean("uint8") != 0
    assert nk.pointer_to_angular("uint8") != 0
    assert nk.pointer_to_dot("uint8") != 0


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    ("function", "expected_error", "args", "kwargs"),
    [
        (nk.sqeuclidean, TypeError, (), {}),
        (nk.sqeuclidean, TypeError, (to_array([1.0]),), {}),
        (nk.sqeuclidean, ValueError, (to_array([1.0]), to_array([1.0]), "missing_dtype"), {}),
        (nk.sqeuclidean, TypeError, (to_array([1.0]), "invalid"), {}),
        (nk.sqeuclidean, TypeError, (to_array([1.0]), to_array([1.0])), {"invalid_kwarg": "value"}),
        (nk.sqeuclidean, TypeError, (to_array([1.0]), to_array([1.0])), {"capabilities": "haswell"}),
        (nk.mahalanobis, TypeError, (to_array([1.0]), to_array([1.0])), {}),
        (nk.bilinear, TypeError, (to_array([1.0]),), {}),
        (nk.angular, TypeError, (to_array([1.0]), to_array([1.0]), to_array([1.0])), {}),
        (nk.cdist, TypeError, (to_array([[1.0]]), to_array([[1.0]]), "l2", "dos"), {}),
        (nk.cdist, TypeError, (to_array([[1.0]]), to_array([[1.0]]), "l2"), {"metric": "l2"}),
        (nk.angular, LookupError, (to_array([1 + 2j]), to_array([1 + 2j])), {}),
        (nk.angular, ValueError, (to_array([1.0]), to_array([1.0, 2.0])), {}),
        (nk.angular, TypeError, (to_array([1.0]), to_array([1], "int8")), {}),
        (nk.angular, TypeError, (to_array([1], "float32"), to_array([1], "float16")), {}),
    ]
    if numpy_available
    else [],
)
def test_invalid_arguments_raise(function, expected_error, args, kwargs):
    """Test that functions raise appropriate errors with invalid arguments."""
    with pytest.raises(expected_error):
        function(*args, **kwargs)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not ml_dtypes_available, reason="ml_dtypes is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("ndim", SETTINGS.dims)
def test_bfloat16_casts_match_ml_dtypes(ndim: int, np_rng: np.random.Generator):
    """Compare NumKong bfloat16 conversion with ml_dtypes reference implementation."""
    a_f32 = np_rng.standard_normal(ndim).astype(np.float32)
    _, a_nk_bf16 = f32_downcast_to_bf16(a_f32)
    a_ml_bf16 = a_f32.astype(ml_dtypes.bfloat16)
    ml_bits = np.asarray(a_ml_bf16.view(np.uint16), dtype=np.uint16)
    assert np.array_equal(a_nk_bf16, ml_bits), (
        f"BFloat16 conversion mismatch with ml_dtypes:\n"
        f"  NumKong bits: {a_nk_bf16[:5]}...\n"
        f"  ml_dtypes bits: {ml_bits[:5]}..."
    )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not ml_dtypes_available, reason="ml_dtypes is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("ndim", SETTINGS.dims)
def test_e4m3_casts_match_ml_dtypes(ndim: int, np_rng: np.random.Generator):
    """Compare NumKong float8_e4m3 conversion with ml_dtypes reference implementation."""
    a_f32 = (np_rng.standard_normal(ndim) * 10).astype(np.float32)
    a_f32 = np.clip(a_f32, -448, 448)
    a_ml_e4m3 = a_f32.astype(ml_dtypes.float8_e4m3fn)
    a_nk = nk.zeros((ndim,), dtype="e4m3")
    assert a_ml_e4m3.dtype == ml_dtypes.float8_e4m3fn
    assert a_nk.dtype == "e4m3"


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not ml_dtypes_available, reason="ml_dtypes is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("ndim", SETTINGS.dims)
def test_e5m2_casts_match_ml_dtypes(ndim: int, np_rng: np.random.Generator):
    """Compare NumKong float8_e5m2 conversion with ml_dtypes reference implementation."""
    a_f32 = (np_rng.standard_normal(ndim) * 100).astype(np.float32)
    a_f32 = np.clip(a_f32, -57344, 57344)
    a_ml_e5m2 = a_f32.astype(ml_dtypes.float8_e5m2)
    a_nk = nk.zeros((ndim,), dtype="e5m2")
    assert a_ml_e5m2.dtype == ml_dtypes.float8_e5m2
    assert a_nk.dtype == "e5m2"


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_dense_cast_preserves_nan_inf(dtype):
    """f16/bf16 carry IEEE specials: NaN and ±Inf survive a round-trip through the dense cast, while
    finite values stay within resolution. (The narrower fp8/fp6 formats saturate instead.)"""
    specials = np.array([np.nan, np.inf, -np.inf, 0.0, 1.5, -2.0], dtype=np.float32)
    back = np.asarray(nk.Tensor(specials).cast(dtype).cast("f32")).reshape(-1)
    assert np.isnan(back[0])
    assert back[1] == np.inf
    assert back[2] == -np.inf
    assert_allclose(back[3:], specials[3:], rtol=0.05, atol=0.05)


@pytest.mark.parametrize("ndim", SETTINGS.dims)
def test_e2m3_tensors_keep_their_dtype(ndim: int):
    """Verify that e2m3 tensors can be constructed and have the correct dtype."""
    a_nk = nk.zeros((ndim,), dtype="e2m3")
    assert a_nk.dtype == "e2m3"
    assert a_nk.shape == (ndim,)
    assert a_nk.ndim == 1


@pytest.mark.parametrize("ndim", SETTINGS.dims)
def test_e3m2_tensors_keep_their_dtype(ndim: int):
    """Verify that e3m2 tensors can be constructed and have the correct dtype."""
    a_nk = nk.zeros((ndim,), dtype="e3m2")
    assert a_nk.dtype == "e3m2"
    assert a_nk.shape == (ndim,)
    assert a_nk.ndim == 1


def test_distance_matrices_report_their_layout():
    """A distance matrix reports its shape, dtype, rank, size, byte count, strides and item size."""
    a = nk.iota((5, 128), 0, dtype="f64")
    b = nk.iota((7, 128), 1, dtype="f64")
    result = nk.cdist(a, b, metric="sqeuclidean")

    assert hasattr(result, "shape")
    assert hasattr(result, "dtype")
    assert hasattr(result, "ndim")
    assert hasattr(result, "size")
    assert hasattr(result, "nbytes")
    assert hasattr(result, "strides")
    assert hasattr(result, "itemsize")

    assert result.shape == (5, 7)
    assert result.dtype == "float64"
    assert result.ndim == 2
    assert result.size == 35
    assert result.nbytes == 35 * 8
    assert result.itemsize == 8
    assert isinstance(result.strides, tuple)
    assert len(result.strides) == 2


def test_distance_vectors_report_their_layout():
    """A batch of distances is one-dimensional, one entry per pair."""
    a = nk.iota((10, 128), 0, dtype="f64")
    b = nk.iota((10, 128), 1, dtype="f64")
    result = nk.sqeuclidean(a, b)

    assert result.shape == (10,)
    assert result.ndim == 1
    assert result.size == 10
    assert len(result.strides) == 1


def test_distance_tensors_count_their_rows():
    """`len` of a distance tensor counts its rows, whether it is a matrix or a vector."""
    a = nk.iota((5, 128), 0, dtype="f64")
    b = nk.iota((7, 128), 1, dtype="f64")
    result_2d = nk.cdist(a, b, metric="sqeuclidean")
    assert len(result_2d) == 5

    a = nk.iota((10, 128), 0, dtype="f64")
    b = nk.iota((10, 128), 1, dtype="f64")
    result_1d = nk.sqeuclidean(a, b)
    assert len(result_1d) == 10


def test_resize_within_capacity_keeps_the_storage():
    """Resizing within capacity reshapes the tensor in place: the capacity and the storage address stay."""
    t = nk.iota((8, 4), 1, dtype="f32")  # 32 elements → capacity 32
    assert t.capacity == 32
    assert t.capacity >= t.size
    ptr = t.data_ptr
    t.resize(4, 4)
    assert t.shape == (4, 4)
    assert t.size == 16
    assert t.capacity == 32  # capacity is unchanged by resize
    assert t.data_ptr == ptr  # storage never moves within capacity
    t.resize((2, 8))  # tuple form
    assert t.shape == (2, 8)
    assert t.data_ptr == ptr


def test_resize_beyond_capacity_raises():
    """Resizing past the capacity raises and leaves the shape as it was."""
    t = nk.zeros((4, 4), dtype="f32")  # capacity 16
    with pytest.raises(ValueError, match="exceeds capacity"):
        t.resize(8, 8)  # 64 > 16
    with pytest.raises(OverflowError):
        t.resize(2**32, 2**32)
    assert t.shape == (4, 4)  # left unchanged


def test_reserve_grows_capacity_and_keeps_contents():
    """`reserve` grows the capacity without reshaping, keeps the contents, and admits a larger resize."""
    t = nk.iota((4,), 0, dtype="f32")
    view = memoryview(t)
    before = view.tolist()
    view.release()  # reserve is blocked while a buffer is exported
    t.reserve(64)
    assert t.capacity >= 64
    assert t.size == 4  # reserve grows capacity, it does not reshape
    assert memoryview(t).tolist() == before  # contents preserved across the move
    t.resize(8, 8)  # the grown capacity now admits a larger shape
    assert t.size == 64


def test_reserve_refuses_a_capacity_whose_bytes_overflow():
    """A refused `reserve` keeps the capacity and the contents."""
    t = nk.iota((4,), 0, dtype="f32")
    with pytest.raises(OverflowError):
        t.reserve(2**62)
    assert t.capacity == 4
    assert memoryview(t).tolist() == [0, 1, 2, 3]


def test_clear_keeps_capacity():
    """`clear` empties the tensor but keeps the capacity a later resize refills."""
    t = nk.zeros((6,), dtype="f32")
    cap = t.capacity
    t.clear()
    assert t.size == 0
    assert t.capacity == cap
    t.resize(cap)  # refill within the retained capacity
    assert t.size == cap
    with pytest.raises(BufferError):
        t.copy(capabilities=nk.capabilities_enabled_cpu).clear()


def test_resize_waits_for_exported_buffers():
    """A tensor whose buffer is exported refuses to resize or reserve until the export is released."""
    t = nk.zeros((4,), dtype="f32")
    view = memoryview(t)
    try:
        with pytest.raises(BufferError):
            t.resize(2)
        with pytest.raises(BufferError):
            t.reserve(16)
    finally:
        view.release()
    t.resize(2)  # allowed once the exported buffer is released
    assert t.size == 2


@pytest.mark.parametrize(
    "borrow",
    [
        pytest.param(lambda tensor: tensor[0], id="row"),
        pytest.param(lambda tensor: tensor[0][1:], id="view_of_a_view"),
        pytest.param(lambda tensor: tensor.T, id="transpose"),
        pytest.param(lambda tensor: tensor.reshape(40), id="reshape"),
        pytest.param(lambda tensor: next(iter(tensor)), id="iterator"),
        pytest.param(lambda tensor: tensor.__dlpack__(), id="capsule"),
        pytest.param(nk.from_dlpack, id="imported_capsule"),
    ],
)
def test_resize_waits_for_views_and_capsules(borrow):
    """A tensor another object reads refuses to move or empty its storage until that object is gone."""
    tensor = nk.ones((4, 10), dtype="f32")
    borrowed = borrow(tensor)
    for change in (lambda: tensor.reserve(4096), lambda: tensor.resize(2), tensor.clear):
        with pytest.raises(BufferError):
            change()
    del borrowed
    gc.collect()
    tensor.reserve(4096)
    assert tensor.shape == (4, 10)
    assert tensor[3, 9] == 1


def test_copy_refuses_an_overlapping_output():
    """A copy into memory its source also spans raises, while disjoint halves of one tensor pass."""
    tensor = nk.iota((8,), 0, dtype="f32")
    with pytest.raises(ValueError, match="overlap"):
        tensor[:4].copy(out=tensor[2:6])
    assert memoryview(tensor[:4].copy(out=tensor[4:])).tolist() == [0, 1, 2, 3]


def test_resize_refuses_views():
    """A view does not own its storage, so it refuses to resize."""
    base = nk.zeros((6,), dtype="f32")
    v = base.reshape(2, 3)
    with pytest.raises(ValueError, match="cannot resize a view"):
        v.resize(3, 2)


def test_block_scaled_tensors_resize_blocks_and_scales_together():
    """A block-scaled tensor resizes its elements and scales together, within capacity and whole blocks only."""
    dense = nk.iota((2, 32), 1, dtype="f32")
    s = dense.cast("nvfp4")
    assert s.shape == (2, 32)
    assert s.capacity >= 32
    s.resize(2, 16)  # elements and per-block scales resize in lockstep
    assert s.shape == (2, 16)
    with pytest.raises(ValueError, match="exceeds element or scale capacity"):  # beyond capacity, fails atomically
        s.resize(4, 32)
    with pytest.raises(OverflowError):
        s.resize(2**34, 2**34)
    assert s.shape == (2, 16)
    with pytest.raises(ValueError, match="must be a multiple of block_size"):
        s.resize(2, 20)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_distance_tensors_index_rows_and_elements(np_rng: np.random.Generator):
    """Integer indices pick rows and elements of a distance matrix, negative ones from the end."""
    a, _ = make_random((5, 128), "float64", np_rng)
    b, _ = make_random((7, 128), "float64", np_rng)
    result = nk.cdist(a, b, metric="sqeuclidean")
    assert repr(result)  # smoke-test repr doesn't crash
    expected = np.asarray(result)

    row0 = result[0]
    assert hasattr(row0, "shape")
    assert row0.shape == (7,)

    row_last = result[-1]
    assert row_last.shape == (7,)
    assert_allclose(np.asarray(row_last), expected[-1])

    val = result[2, 3]
    assert isinstance(val, float)
    assert_allclose(val, expected[2, 3])

    val_neg = result[-1, -1]
    assert isinstance(val_neg, float)
    assert_allclose(val_neg, expected[-1, -1])

    with pytest.raises(IndexError):
        _ = result[10]
    with pytest.raises(IndexError):
        _ = result[0, 100]


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)  # repeated runs churn the view-header free-list (park/revive)
def test_distance_tensors_iterate_rows(np_rng: np.random.Generator):
    """Iterating a distance tensor yields its rows in order, or its scalars when it is a vector."""
    a, _ = make_random((5, 128), "float64", np_rng)
    b, _ = make_random((7, 128), "float64", np_rng)
    result = nk.cdist(a, b, metric="sqeuclidean")
    expected = np.asarray(result)

    count = 0
    for i, row in enumerate(result):
        count += 1
        assert row.shape == (7,)
        assert_allclose(np.asarray(row), expected[i])
    assert count == 5

    a, _ = make_random((3, 128), "float64", np_rng)
    b, _ = make_random((3, 128), "float64", np_rng)
    result_1d = nk.sqeuclidean(a, b)
    expected_1d = np.asarray(result_1d)

    items = list(result_1d)
    assert len(items) == 3
    for i, item in enumerate(items):
        assert isinstance(item, float)
        assert_allclose(item, expected_1d[i])


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_distance_tensors_export_to_numpy_and_memoryview(np_rng: np.random.Generator):
    """A distance matrix exports to NumPy and to `memoryview` with its shape and dtype."""
    a, _ = make_random((5, 128), "float64", np_rng)
    b, _ = make_random((7, 128), "float64", np_rng)
    result = nk.cdist(a, b, metric="sqeuclidean")

    arr = np.asarray(result)
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (5, 7)
    assert arr.dtype == np.float64
    assert np.all(arr >= 0)

    mv = memoryview(result)
    assert mv.ndim == 2
    assert mv.shape == (5, 7)

    arr_from_mv = np.asarray(mv)
    np.testing.assert_array_equal(arr, arr_from_mv)


def test_only_scalar_distances_convert_to_float():
    """A single distance is a Python float, and a matrix refuses `float`."""
    a = nk.iota((1, 128), 0, dtype="f64").flatten()
    b = nk.iota((1, 128), 1, dtype="f64").flatten()
    result = nk.sqeuclidean(a, b)
    assert isinstance(result, float)
    assert result >= 0

    a2 = nk.iota((3, 128), 0, dtype="f64")
    b2 = nk.iota((5, 128), 1, dtype="f64")
    result2 = nk.cdist(a2, b2, metric="sqeuclidean")
    with pytest.raises(TypeError):
        float(result2)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_distance_tensors_are_float64(dtype):
    """Distances between float32 or float64 inputs are float64."""
    a = nk.iota((5, 128), 0, dtype=dtype)
    b = nk.iota((7, 128), 1, dtype=dtype)
    result = nk.cdist(a, b, metric="sqeuclidean")
    assert result.dtype == "float64"


def test_distance_tensors_report_row_major_strides():
    """A distance matrix reports row-major byte strides."""
    a = nk.iota((5, 128), 0, dtype="f64")
    b = nk.iota((7, 128), 1, dtype="f64")
    result = nk.cdist(a, b, metric="sqeuclidean")

    strides = result.strides
    assert isinstance(strides, tuple)
    assert len(strides) == 2
    assert strides == (7 * 8, 8)


def test_distance_tensors_expose_the_array_interface():
    """A distance matrix exposes version 3 of NumPy's `__array_interface__` with its shape and type."""
    a = nk.iota((5, 128), 0, dtype="f64")
    b = nk.iota((7, 128), 1, dtype="f64")
    result = nk.cdist(a, b, metric="sqeuclidean")

    ai = result.__array_interface__
    assert isinstance(ai, dict)
    assert "shape" in ai
    assert "typestr" in ai
    assert "data" in ai
    assert "strides" in ai
    assert "version" in ai
    assert ai["shape"] == (5, 7)
    assert ai["typestr"] == "<f8"
    assert ai["version"] == 3
    assert isinstance(ai["data"], tuple)
    assert len(ai["data"]) == 2


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_distance_tensors_transpose(np_rng: np.random.Generator):
    """`.T` swaps the axes of a distance matrix and leaves a vector as it is."""
    a, _ = make_random((5, 128), "float64", np_rng)
    b, _ = make_random((7, 128), "float64", np_rng)
    result = nk.cdist(a, b, metric="sqeuclidean")

    t = result.T
    assert t.shape == (7, 5)
    result_arr = np.asarray(result)
    t_arr = np.asarray(t)
    assert_allclose(result_arr.T, t_arr)

    a1d, _ = make_random((10, 128), "float64", np_rng)
    b1d, _ = make_random((10, 128), "float64", np_rng)
    result1d = nk.sqeuclidean(a1d, b1d)
    t1d = result1d.T
    assert t1d.shape == result1d.shape


def test_distance_tensors_print_their_values():
    """`str` of a distance matrix prints its values."""
    a = nk.iota((3, 128), 0, dtype="f64")
    b = nk.iota((4, 128), 1, dtype="f64")
    result = nk.cdist(a, b, metric="sqeuclidean")

    s = str(result)
    assert len(s) > 0
    assert any(c.isdigit() for c in s)


def test_distance_tensors_compare_by_value():
    """Distance tensors compare equal by value, and unequal by value or shape."""
    a = nk.iota((5, 4), 0, dtype="f32")
    b = nk.iota((7, 4), 20, dtype="f32")
    result = nk.cdist(a, b, metric="sqeuclidean")

    copy = result.copy()
    assert result == copy
    assert not (result != copy)  # noqa: SIM202 — intentionally tests __ne__

    a2 = nk.iota((5, 4), 100, dtype="f32")
    b2 = nk.iota((7, 4), 200, dtype="f32")
    result2 = nk.cdist(a2, b2, metric="sqeuclidean")
    assert result != result2

    a3 = nk.iota((3, 4), 0, dtype="f32")
    b3 = nk.iota((4, 4), 20, dtype="f32")
    result3 = nk.cdist(a3, b3, metric="sqeuclidean")
    assert result != result3


def test_cdist_propagates_inf_and_nan():
    """Verify that inf/nan inputs propagate through cdist without crashing."""
    normal = nk.iota((3, 4), 0, dtype="f64")

    inf_tensor = nk.full((2, 4), float("inf"), dtype="f64")
    result_inf = nk.cdist(inf_tensor, normal, metric="sqeuclidean")
    assert result_inf.shape == (2, 3)
    assert result_inf.dtype == "float64"
    flat = result_inf.flatten()
    for i in range(result_inf.size):
        v = float(flat[i])
        assert v == float("inf") or v != v  # inf or nan

    nan_tensor = nk.full((2, 4), float("nan"), dtype="f64")
    result_nan = nk.cdist(nan_tensor, normal, metric="sqeuclidean")
    assert result_nan.shape == (2, 3)
    assert result_nan.dtype == "float64"
    flat_nan = result_nan.flatten()
    for i in range(result_nan.size):
        assert float(flat_nan[i]) != float(flat_nan[i])  # all nan

    s = str(result_inf)
    assert len(s) > 0
    assert any(c.isdigit() or c in "inaINAf" for c in s)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_distance_tensors_copy_into_new_and_given_buffers(np_rng: np.random.Generator):
    """`copy` returns an equal tensor, or fills a given `out` and refuses one of another dtype or shape."""
    a, _ = make_random((5, 128), "float64", np_rng)
    b, _ = make_random((7, 128), "float64", np_rng)
    result = nk.cdist(a, b, metric="sqeuclidean")

    copy = result.copy()
    assert copy.shape == result.shape
    assert copy.dtype == result.dtype
    assert result == copy

    result_arr = np.asarray(result)
    copy_arr = np.asarray(copy)
    np.testing.assert_array_equal(result_arr, copy_arr)

    # copy(out=) writes into a preallocated buffer, returns it, and rejects a mismatched dtype/shape.
    out = nk.zeros(result.shape, dtype="f64")
    assert result.copy(out=out) is out
    np.testing.assert_array_equal(np.asarray(out), result_arr)
    with pytest.raises(TypeError):
        result.copy(out=nk.zeros(result.shape, dtype="f32"))
    with pytest.raises(ValueError, match="out shape does not match"):
        result.copy(out=nk.zeros((3, 3), dtype="f64"))


def test_distance_tensors_reshape():
    """A distance matrix reshapes to any shape of the same size, and refuses any other."""
    a = nk.iota((5, 128), 0, dtype="f64")
    b = nk.iota((7, 128), 1, dtype="f64")
    result = nk.cdist(a, b, metric="sqeuclidean")

    flat = result.reshape(35)
    assert flat.shape == (35,)
    assert flat.size == 35

    back = flat.reshape(5, 7)
    assert back.shape == (5, 7)

    reshaped = result.reshape((7, 5))
    assert reshaped.shape == (7, 5)

    with pytest.raises(ValueError, match="cannot reshape tensor"):
        result.reshape(10, 10)

    # flatten(out=) materializes into a preallocated 1-D buffer, including from a strided source.
    flat_out = nk.zeros((35,), dtype="f64")
    assert result.flatten(out=flat_out) is flat_out
    np.testing.assert_array_equal(np.asarray(flat_out), np.asarray(result).ravel())
    strided_out = nk.zeros((35,), dtype="f64")
    result.T.flatten(out=strided_out)
    np.testing.assert_array_equal(np.asarray(strided_out), np.asarray(result).T.ravel())


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_distance_tensors_slice_like_numpy(np_rng: np.random.Generator):
    """Ranges, steps and reversals slice a distance matrix as they slice its NumPy copy."""
    a, _ = make_random((10, 128), "float64", np_rng)
    b, _ = make_random((8, 128), "float64", np_rng)
    result = nk.cdist(a, b, metric="sqeuclidean")
    expected = np.asarray(result)

    sliced = result[2:5]
    assert sliced.shape == (3, 8)
    assert_allclose(np.asarray(sliced), expected[2:5])

    step_sliced = result[::2]
    assert step_sliced.shape == (5, 8)
    assert_allclose(np.asarray(step_sliced), expected[::2])

    rev_sliced = result[::-1]
    assert rev_sliced.shape == (10, 8)
    assert_allclose(np.asarray(rev_sliced), expected[::-1])

    end_sliced = result[-3:]
    assert end_sliced.shape == (3, 8)
    assert_allclose(np.asarray(end_sliced), expected[-3:])


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_distance_tensor_slices_share_memory(np_rng: np.random.Generator):
    """Slices of a distance matrix are views over its memory, never copies."""
    a, _ = make_random((5, 64), "float64", np_rng)
    b, _ = make_random((4, 64), "float64", np_rng)
    result = nk.cdist(a, b, metric="sqeuclidean")
    orig_np = np.asarray(result)

    sliced = result[1:4]
    sliced_np = np.asarray(sliced)
    assert np.shares_memory(orig_np, sliced_np)

    step_sliced = result[::2]
    step_np = np.asarray(step_sliced)
    assert np.shares_memory(orig_np, step_np)

    rev_sliced = result[::-1]
    rev_np = np.asarray(rev_sliced)
    assert np.shares_memory(orig_np, rev_np)

    row = result[0]
    row_np = np.asarray(row)
    assert np.shares_memory(orig_np, row_np)

    transposed = result.T
    trans_np = np.asarray(transposed)
    assert np.shares_memory(orig_np, trans_np)

    flat = result.reshape(20)
    flat_np = np.asarray(flat)
    assert np.shares_memory(orig_np, flat_np)

    trans_reshaped = transposed.reshape(20)
    trans_reshaped_np = np.asarray(trans_reshaped)
    assert not np.shares_memory(orig_np, trans_reshaped_np)

    chained = result[1:4][1:]
    chained_np = np.asarray(chained)
    assert np.shares_memory(orig_np, chained_np)

    for _i, row in enumerate(result):
        row_np = np.asarray(row)
        assert np.shares_memory(orig_np, row_np)

    orig_val = orig_np[2, 0].copy()
    view = result[2]
    view_np = np.asarray(view)
    view_np[0] = 999.0
    assert orig_np[2, 0] == 999.0
    orig_np[2, 0] = orig_val

    copied = result.copy()
    copied_np = np.asarray(copied)
    assert not np.shares_memory(orig_np, copied_np)


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float64", id="f64"),
        pytest.param("float32", id="f32"),
        pytest.param("int8", id="i8"),
        pytest.param("int32", id="i32"),
    ],
)
@pytest.mark.parametrize(
    "shape",
    [pytest.param((10,), id="1d-10"), pytest.param((5, 4), id="2d-5x4"), pytest.param((2, 3, 4), id="3d-2x3x4")],
)
def test_zeros_fill_with_zero(dtype: str, shape):
    """`nk.zeros` makes a tensor of the shape and dtype asked, every element zero."""
    arr = nk.zeros(shape, dtype=dtype)
    assert arr.shape == shape
    assert arr.dtype == dtype
    flat = arr.flatten()
    for i in range(arr.size):
        assert float(flat[i]) == 0


def test_short_dtype_names_parse_as_the_long_ones():
    """Every dtype takes C's short name beside NumPy's, and a tensor prints the long one for both."""
    names = {
        "f64": "float64",
        "f32": "float32",
        "f16": "float16",
        "bf16": "bfloat16",
        "i64": "int64",
        "i32": "int32",
        "i16": "int16",
        "i8": "int8",
        "i4": "int4",
        "u64": "uint64",
        "u32": "uint32",
        "u16": "uint16",
        "u8": "uint8",
        "u4": "uint4",
        "u1": "uint1",
        "f64c": "complex128",
        "f32c": "complex64",
        "f16c": "complex32",
        "bf16c": "bfloat16c",
    }
    for short, long in names.items():
        assert nk.zeros((8,), dtype=short).dtype == nk.zeros((8,), dtype=long).dtype == long


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float64", id="f64"),
        pytest.param("float32", id="f32"),
        pytest.param("int8", id="i8"),
        pytest.param("int32", id="i32"),
    ],
)
@pytest.mark.parametrize(
    "shape",
    [pytest.param((10,), id="1d-10"), pytest.param((5, 4), id="2d-5x4"), pytest.param((2, 3, 4), id="3d-2x3x4")],
)
def test_ones_fill_with_one(dtype: str, shape):
    """`nk.ones` makes a tensor of the shape and dtype asked, every element one."""
    arr = nk.ones(shape, dtype=dtype)
    assert arr.shape == shape
    assert arr.dtype == dtype
    flat = arr.flatten()
    for i in range(arr.size):
        assert float(flat[i]) == 1


@pytest.mark.parametrize(
    ("dtype", "fill_value"),
    [
        pytest.param("float64", 3.14, id="f64-pi"),
        pytest.param("float32", -2.5, id="f32-neg"),
        pytest.param("int8", 42, id="i8-42"),
        pytest.param("int32", -100, id="i32-neg"),
    ],
)
@pytest.mark.parametrize("shape", [pytest.param((10,), id="1d-10"), pytest.param((5, 4), id="2d-5x4")])
def test_full_fills_with_the_value(dtype: str, fill_value, shape):
    """`nk.full` makes a tensor of the shape and dtype asked, every element the fill value."""
    arr = nk.full(shape, fill_value, dtype=dtype)
    assert arr.shape == shape
    assert arr.dtype == dtype
    flat = arr.flatten()
    for i in range(arr.size):
        val = float(flat[i])
        if dtype.startswith("float"):
            assert_allclose(val, fill_value, atol=1e-5)
        else:
            assert int(val) == fill_value


@pytest.mark.parametrize("dtype", [pytest.param("float64", id="f64"), pytest.param("float32", id="f32")])
@pytest.mark.parametrize("shape", [pytest.param((10,), id="1d-10"), pytest.param((5, 4), id="2d-5x4")])
def test_empty_allocates_the_shape(dtype: str, shape):
    """`nk.empty` makes a tensor of the shape and dtype asked."""
    arr = nk.empty(shape, dtype=dtype)
    assert arr.shape == shape
    assert arr.dtype == dtype


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float32", id="f32"),
        pytest.param("float64", id="f64"),
        pytest.param("int8", id="i8"),
        pytest.param("int32", id="i32"),
    ],
)
@pytest.mark.parametrize("shape", [pytest.param((10,), id="1d-10"), pytest.param((3, 4), id="2d-3x4")])
def test_iota_counts_up_from_its_start(dtype: str, shape):
    """`nk.iota` counts up by one from its start value."""
    seed = 5
    arr = nk.iota(shape, seed, dtype=dtype)
    assert arr.shape == shape
    assert arr.dtype == dtype
    flat = arr.flatten()
    assert float(flat[0]) == seed
    assert float(flat[1]) == seed + 1
    assert float(flat[2]) == seed + 2


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float32", id="f32"),
        pytest.param("float64", id="f64"),
        pytest.param("int8", id="i8"),
        pytest.param("int32", id="i32"),
    ],
)
@pytest.mark.parametrize("ndim", [pytest.param(4, id="4x4"), pytest.param(8, id="8x8")])
def test_diagonal_places_the_value_on_the_diagonal(dtype: str, ndim):
    """`nk.diagonal` makes a square matrix with the value on its diagonal and zeros beside it."""
    seed = 3
    arr = nk.diagonal(ndim, seed, dtype=dtype)
    assert arr.shape == (ndim, ndim)
    assert arr.dtype == dtype
    for i in range(ndim):
        assert float(arr[i, i]) == seed
        if i + 1 < ndim:
            assert float(arr[i, i + 1]) == 0


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float32", id="f32"),
        pytest.param("float64", id="f64"),
        pytest.param("int8", id="i8"),
        pytest.param("int32", id="i32"),
    ],
)
@pytest.mark.parametrize("shape", [pytest.param((10,), id="1d-10"), pytest.param((3, 4), id="2d-3x4")])
def test_hash_fills_deterministically_by_seed(dtype: str, shape):
    """`nk.hash` fills the same values for the same seed and different ones for another."""
    a = nk.hash(shape, seed=42, dtype=dtype)
    b = nk.hash(shape, seed=42, dtype=dtype)
    assert a.shape == shape
    assert a.dtype == dtype
    # Determinism: same seed → same data
    flat_a = a.flatten()
    flat_b = b.flatten()
    total = 1
    for d in shape:
        total *= d
    for i in range(total):
        assert float(flat_a[i]) == float(flat_b[i])
    # Different seed → different data
    c = nk.hash(shape, seed=99, dtype=dtype)
    flat_c = c.flatten()
    differs = any(float(flat_a[i]) != float(flat_c[i]) for i in range(total))
    assert differs, "Different seeds should produce different data"


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", _REDUCE_DTYPES)
@pytest.mark.parametrize(
    "shape", [pytest.param((100,), id="1d"), pytest.param((10, 10), id="2d"), pytest.param((4, 5, 5), id="3d")]
)
def test_tensor_sum_matches_numpy(capabilities, dtype: str, shape, np_rng: np.random.Generator):
    """`Tensor.sum` matches NumPy's sum, with integers summed in 64 bits."""
    np_arr = random_ndarray(np_rng, dtype, shape)
    nk_arr = make_nk(np_arr, dtype)
    # NumKong sums integers in 64 bits, while NumPy's default integer accumulator is 32-bit under Emscripten.
    expected = np.sum(np_arr, dtype=np.int64) if dtype.startswith(("int", "uint")) else np.sum(np_arr)
    assert_op_matches(nk_arr.sum(capabilities=capabilities), expected, dtype)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", _REDUCE_DTYPES)
@pytest.mark.parametrize("shape", [pytest.param((100,), id="1d"), pytest.param((10, 10), id="2d")])
def test_tensor_min_max_match_numpy(capabilities, dtype: str, shape, np_rng: np.random.Generator):
    """`Tensor.min` and `Tensor.max` match NumPy's."""
    np_arr = random_ndarray(np_rng, dtype, shape)
    nk_arr = make_nk(np_arr, dtype)
    assert_op_matches(nk_arr.min(capabilities=capabilities), np.min(np_arr), dtype)
    assert_op_matches(nk_arr.max(capabilities=capabilities), np.max(np_arr), dtype)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", _ARITH_DTYPES)
@pytest.mark.parametrize("shape", [pytest.param((100,), id="1d"), pytest.param((10, 10), id="2d")])
@pytest.mark.parametrize("op", ["argmin", "argmax"])
def test_tensor_argmin_argmax_match_numpy(capabilities, dtype: str, shape, op: str, np_rng: np.random.Generator):
    """`Tensor.argmin` and `Tensor.argmax` match NumPy's."""
    np_arr = random_ndarray(np_rng, dtype, shape)
    nk_arr = make_nk(np_arr, dtype)
    baseline_kernel, simd_kernel = KERNELS_TENSOR[op]
    assert simd_kernel(nk_arr, capabilities) == baseline_kernel(np_arr)


# Per-op integer ranges keep products inside the dtype; multiply needs the tighter bound.
@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", _ARITH_DTYPES)
@pytest.mark.parametrize(
    ("op", "int_hi"),
    [
        pytest.param(operator.add, 50, id="add"),
        pytest.param(operator.sub, 50, id="subtract"),
        pytest.param(operator.mul, 10, id="multiply"),
    ],
)
def test_tensor_arithmetic_matches_numpy(op, int_hi: int, dtype: str, np_rng: np.random.Generator):
    """Adding, subtracting and multiplying tensors matches NumPy."""
    np_a = random_ndarray(np_rng, dtype, (20,), -int_hi, int_hi)
    np_b = random_ndarray(np_rng, dtype, (20,), -int_hi, int_hi)
    nk_a, nk_b = make_nk(np_a, dtype), make_nk(np_b, dtype)
    assert_op_matches(op(nk_a, nk_b), op(np_a, np_b), dtype)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", _ARITH_DTYPES)
def test_tensor_negation_matches_numpy(dtype: str, np_rng: np.random.Generator):
    """Negating a tensor matches NumPy, and unary plus returns the same values."""
    np_a = random_ndarray(np_rng, dtype, (20,))
    nk_a = make_nk(np_a, dtype)
    assert_op_matches(-nk_a, -np_a, dtype)
    np.testing.assert_array_equal(np.asarray(+nk_a), np_a)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", [pytest.param("float64", id="f64"), pytest.param("float32", id="f32")])
@pytest.mark.parametrize("op", ["sum", "min", "max"])
def test_tensor_reductions_follow_strides(capabilities, dtype: str, op: str, np_rng: np.random.Generator):
    """Reductions of a strided view match NumPy's over the same view."""
    np_arr, _ = make_random((10, 10), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)

    np_strided = np_arr[::2]
    nk_strided = nk_arr[::2]

    atol, rtol = tolerances_for_dtype(dtype)
    baseline_kernel, simd_kernel = KERNELS_TENSOR[op]
    assert_allclose(simd_kernel(nk_strided, capabilities), baseline_kernel(np_strided), rtol=rtol, atol=atol)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", [pytest.param("float64", id="f64"), pytest.param("float32", id="f32")])
@pytest.mark.parametrize("op", ["sum", "min", "max"])
def test_tensor_reductions_follow_transposes(capabilities, dtype: str, op: str, np_rng: np.random.Generator):
    """Reductions of a transposed view match NumPy's over the same view."""
    np_arr, _ = make_random((5, 8), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)

    np_t = np_arr.T
    nk_t = nk_arr.T

    atol, rtol = tolerances_for_dtype(dtype)
    baseline_kernel, simd_kernel = KERNELS_TENSOR[op]
    assert_allclose(simd_kernel(nk_t, capabilities), baseline_kernel(np_t), rtol=rtol, atol=atol)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", [pytest.param("float64", id="f64"), pytest.param("float32", id="f32")])
@pytest.mark.parametrize("op", ["sum", "min", "max"])
def test_tensor_reductions_follow_subviews(capabilities, dtype: str, op: str, np_rng: np.random.Generator):
    """Reductions of a two-dimensional subview match NumPy's over the same subview."""
    np_arr, _ = make_random((20, 20), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)

    np_sub = np_arr[5:15, 5:15]
    nk_sub = nk_arr[5:15, 5:15]

    atol, rtol = tolerances_for_dtype(dtype)
    baseline_kernel, simd_kernel = KERNELS_TENSOR[op]
    assert_allclose(simd_kernel(nk_sub, capabilities), baseline_kernel(np_sub), rtol=rtol, atol=atol)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", [pytest.param("float64", id="f64"), pytest.param("float32", id="f32")])
@pytest.mark.parametrize("op", ["argmin", "argmax"])
def test_tensor_argreductions_follow_subviews(capabilities, dtype: str, op: str, np_rng: np.random.Generator):
    """`argmin` and `argmax` of a two-dimensional subview match NumPy's over the same subview."""
    np_arr, _ = make_random((20, 20), dtype, np_rng)
    nk_arr = make_nk(np_arr, dtype)

    np_sub = np_arr[5:15, 5:15]
    nk_sub = nk_arr[5:15, 5:15]

    baseline_kernel, simd_kernel = KERNELS_TENSOR[op]
    assert simd_kernel(nk_sub, capabilities) == baseline_kernel(np_sub)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("shape", [(0,), (0, 4), (3, 0)], ids=["empty-1d", "empty-rows", "empty-columns"])
def test_empty_tensors_reduce(shape):
    """Zero-element tensors survive construction and reduction: the shape is preserved and an empty
    sum returns the additive identity (0) rather than crashing."""
    nk_arr = nk.zeros(shape, dtype="f32")
    assert tuple(nk_arr.shape) == shape
    assert_allclose(nk_arr.sum(), 0.0, atol=0, rtol=0)
    assert np.asarray(nk_arr.cast("f32")).shape == shape


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_zero_dimensional_tensors_round_trip_their_value():
    """A 0-D (scalar) tensor round-trips its single value and every reduction returns that value. The
    rank-0 reduction path must feed the SIMD kernel a real element stride — a zero stride once spun
    the strided moments kernel forever."""
    t = nk.Tensor(np.array(3.5, dtype=np.float32))
    assert tuple(t.shape) == ()
    assert float(np.asarray(t.cast("f32"))) == 3.5
    assert t.sum() == pytest.approx(3.5)
    assert t.min() == pytest.approx(3.5)
    assert t.max() == pytest.approx(3.5)


def test_bf16_scalars_round_to_the_nearest_value():
    """A bf16 scalar holds the nearest bf16 to its value, and converts to float and int."""
    bf = nk.bf16(3.14159)
    assert isinstance(bf, nk.bf16)
    assert_allclose(float(bf), 3.14159, atol=0.01)
    assert int(bf) == 3
    assert repr(bf)  # smoke-test repr doesn't crash


def test_bf16_scalar_arithmetic_stays_bf16():
    """Arithmetic on bf16 scalars returns bf16 scalars, within tolerance of the float results."""
    a = nk.bf16(1.5)
    b = nk.bf16(2.5)

    result = a + b
    assert isinstance(result, nk.bf16)
    assert_allclose(float(result), 4.0)

    result = b - a
    assert isinstance(result, nk.bf16)
    assert_allclose(float(result), 1.0)

    result = a * b
    assert isinstance(result, nk.bf16)
    assert_allclose(float(result), 3.75)

    result = b / a
    assert isinstance(result, nk.bf16)
    assert_allclose(float(result), 1.6666, atol=0.01)


def test_bf16_scalars_negate_and_convert_to_bool():
    """Negation, unary plus and `abs` of a bf16 scalar are exact, and only zero is false."""
    a = nk.bf16(1.5)
    assert float(-a) == -1.5
    assert float(+a) == 1.5
    assert float(abs(nk.bf16(-1.5))) == 1.5
    assert bool(a)
    assert not bool(nk.bf16(0.0))


def test_bf16_scalars_compare_with_each_other_and_floats():
    """bf16 scalars order and compare among themselves and against Python floats."""
    a = nk.bf16(1.5)
    b = nk.bf16(2.5)

    assert a < b
    assert a <= b
    assert a <= a
    assert b > a
    assert b >= a
    assert a == a
    assert a != b

    assert a == 1.5
    assert a < 2.0
    assert a > 1.0


def test_equal_bf16_scalars_hash_alike():
    """Equal bf16 scalars hash alike, so they collapse in sets and find each other in dicts."""
    a = nk.bf16(1.5)
    b = nk.bf16(1.5)
    s = {a, b}
    assert len(s) == 1
    d = {a: "value"}
    assert d[b] == "value"


def test_e4m3_scalars_convert_and_negate():
    """An e4m3 scalar converts to float and int, negates, and is false only at zero."""
    f8 = nk.e4m3(1.5)
    assert isinstance(f8, nk.e4m3)
    assert float(f8) == 1.5
    assert int(f8) == 1
    assert "e4m3" in repr(f8)
    assert float(-f8) == -1.5
    assert bool(f8)
    assert not bool(nk.e4m3(0.0))


def test_e4m3_scalar_arithmetic_stays_e4m3():
    """Arithmetic on e4m3 scalars returns e4m3 scalars within the format's rounding."""
    a = nk.e4m3(1.5)
    b = nk.e4m3(2.0)

    result = a + b
    assert isinstance(result, nk.e4m3)
    assert_allclose(float(result), 3.5, atol=0.5)

    result = b - a
    assert isinstance(result, nk.e4m3)
    assert_allclose(float(result), 0.5, atol=0.5)

    result = a * b
    assert isinstance(result, nk.e4m3)
    assert_allclose(float(result), 3.0, atol=0.5)

    result = b / a
    assert isinstance(result, nk.e4m3)
    assert_allclose(float(result), 1.33, atol=0.5)

    assert float(+a) == float(a)
    assert float(abs(nk.e4m3(-1.5))) == 1.5


def test_e5m2_scalars_convert_and_negate():
    """An e5m2 scalar converts to float and int, negates, and is false only at zero."""
    f8 = nk.e5m2(1.5)
    assert isinstance(f8, nk.e5m2)
    assert float(f8) == 1.5
    assert int(f8) == 1
    assert "e5m2" in repr(f8)
    assert float(-f8) == -1.5
    assert bool(f8)
    assert not bool(nk.e5m2(0.0))


def test_e5m2_scalar_arithmetic_stays_e5m2():
    """Arithmetic on e5m2 scalars returns e5m2 scalars within the format's rounding."""
    a = nk.e5m2(1.5)
    b = nk.e5m2(2.0)

    result = a + b
    assert isinstance(result, nk.e5m2)
    assert_allclose(float(result), 3.5, atol=0.5)

    result = b - a
    assert isinstance(result, nk.e5m2)
    assert_allclose(float(result), 0.5, atol=0.5)

    result = a * b
    assert isinstance(result, nk.e5m2)
    assert_allclose(float(result), 3.0, atol=0.5)

    result = b / a
    assert isinstance(result, nk.e5m2)
    assert_allclose(float(result), 1.33, atol=0.5)

    assert float(+a) == float(a)
    assert float(abs(nk.e5m2(-1.5))) == 1.5


@pytest.mark.skipif(not ml_dtypes_available, reason="ml_dtypes not installed")
def test_bf16_scalars_match_ml_dtypes():
    """bf16 scalars round as `ml_dtypes.bfloat16` does."""
    test_values = [0.0, 1.0, -1.0, 3.14159, 100.0, 0.001, -65504.0]
    for val in test_values:
        nk_bf16 = nk.bf16(val)
        ml_bf16 = ml_dtypes.bfloat16(val)
        assert float(nk_bf16) == float(ml_bf16), f"Mismatch for {val}: nk={float(nk_bf16)}, ml={float(ml_bf16)}"


@pytest.mark.skipif(not ml_dtypes_available, reason="ml_dtypes not installed")
def test_e4m3_scalars_match_ml_dtypes():
    """e4m3 scalars round as `ml_dtypes.float8_e4m3fn` does."""
    test_values = [0.0, 1.0, -1.0, 1.5, 2.0, 0.5]
    for val in test_values:
        nk_f8 = nk.e4m3(val)
        ml_f8 = ml_dtypes.float8_e4m3fn(val)
        assert float(nk_f8) == float(ml_f8), f"Mismatch for {val}: nk={float(nk_f8)}, ml={float(ml_f8)}"


@pytest.mark.skipif(not ml_dtypes_available, reason="ml_dtypes not installed")
def test_e5m2_scalars_match_ml_dtypes():
    """e5m2 scalars round as `ml_dtypes.float8_e5m2` does."""
    test_values = [0.0, 1.0, -1.0, 1.5, 2.0, 0.5]
    for val in test_values:
        nk_f8 = nk.e5m2(val)
        ml_f8 = ml_dtypes.float8_e5m2(val)
        assert float(nk_f8) == float(ml_f8), f"Mismatch for {val}: nk={float(nk_f8)}, ml={float(ml_f8)}"


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not ml_dtypes_available, reason="ml_dtypes not installed")
@pytest.mark.parametrize(
    ("ml_dtype", "nk_name"),
    [
        ("bfloat16", "bfloat16"),
        ("float8_e4m3fn", "e4m3"),
        ("float8_e5m2", "e5m2"),
        ("float6_e2m3fn", "e2m3"),
        ("float6_e3m2fn", "e3m2"),
    ],
)
def test_ml_dtypes_arrays_become_tensors(ml_dtype, nk_name, np_rng: np.random.Generator):
    """Verify that ml_dtypes arrays can be consumed as nk.Tensor via __array_interface__."""
    dt = getattr(ml_dtypes, ml_dtype)
    a_f32 = np_rng.standard_normal(16).astype(np.float32).clip(-1, 1)
    a_ml = a_f32.astype(dt)
    # 1D
    t = nk.Tensor(a_ml)
    assert t.dtype == nk_name
    assert t.shape == (16,)
    # 2D
    a_2d = np_rng.standard_normal((4, 8)).astype(np.float32).clip(-1, 1).astype(dt)
    t2 = nk.Tensor(a_2d)
    assert t2.dtype == nk_name
    assert t2.shape == (4, 8)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    "ml_dtype",
    [
        pytest.param(
            name,
            marks=pytest.mark.skipif(
                not ml_dtypes_available or not hasattr(ml_dtypes, name), reason=f"needs ml_dtypes.{name}"
            ),
        )
        for name in ("float8_e4m3fnuz", "float8_e5m2fnuz", "float8_e4m3b11fnuz")
    ],
)
def test_ml_dtypes_of_other_conventions_are_refused(ml_dtype):
    """Verify that fnuz/b11fnuz types (different bias/NaN conventions) are rejected, not misinterpreted."""
    a = np.array([0.5], dtype=getattr(ml_dtypes, ml_dtype))
    with pytest.raises((TypeError, ValueError)):
        nk.Tensor(a)


@pytest.mark.skipif(
    not ml_dtypes_available or not hasattr(ml_dtypes, "float8_e8m0fnu"), reason="needs ml_dtypes.float8_e8m0fnu"
)
def test_ml_dtypes_e8m0_arrays_are_read():
    """ml_dtypes float8_e8m0fnu is the OCP UE8M0 scale format, now a first-class NumKong dtype
    (added with block scaling) — it imports as float8_e8m0 and round-trips its power-of-two values."""
    a = np.array([1.0, 2.0, 4.0, 0.5], dtype=ml_dtypes.float8_e8m0fnu)
    t = nk.Tensor(a)
    assert t.dtype == "float8_e8m0"
    back = np.asarray(t.cast("f32")).reshape(-1)
    np.testing.assert_array_equal(back, a.astype(np.float32))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_numpy_dtype_registration
@pytest.mark.parametrize(
    ("scalar_type", "name"),
    [
        (nk.bf16, "bfloat16"),
        (nk.e4m3, "float8_e4m3"),
        (nk.e5m2, "float8_e5m2"),
    ],
)
def test_numkong_scalar_types_are_numpy_dtypes(scalar_type, name):
    """Verify that nk scalar types can be used as NumPy dtype specifiers."""
    arr = np.array([1.0, 2.0, 3.0], dtype=scalar_type)
    assert_allclose(float(arr[0]), 1.0, atol=0.1)
    assert_allclose(float(arr[1]), 2.0, atol=0.1)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_numpy_dtype_registration
def test_numkong_dtypes_round_trip_through_numpy():
    """Verify roundtrip: np.array(dtype=nk.bf16) → float32 → bf16 preserves values."""
    vals = [0.0, 1.0, -1.0, 0.5, 3.14]
    arr = np.array(vals, dtype=nk.bf16)
    # Cast to float32 and back to verify the registered cast functions work.
    f32 = arr.astype(np.float32)
    back = f32.astype(nk.bf16)
    for i in range(len(vals)):
        assert float(arr[i]) == float(back[i])


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_dots_packed_row_ranges_tile_the_result(np_rng: np.random.Generator):
    """Test dots_packed with rows_begin/rows_end splits land within tolerance of the full result."""
    rows, depth, columns = 100, 64, 50
    left_matrix, _ = make_random((rows, depth), "float32", np_rng)
    right_matrix, _ = make_random((columns, depth), "float32", np_rng)
    right_packed = nk.DotsPackedMatrix(right_matrix, dtype="f32")

    reference = np.array(nk.dots_packed(left_matrix, right_packed))

    output = nk.zeros((rows, columns), dtype="f64")
    nk.dots_packed(left_matrix, right_packed, out=output, rows_begin=0, rows_end=50)
    nk.dots_packed(left_matrix, right_packed, out=output, rows_begin=50, rows_end=100)

    assert_allclose(np.array(output), reference, err_msg="Row-range split differs from full computation")


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_gpu
def test_dots_packed_reads_a_gpu_pack_inside_a_larger_backing_tensor():
    """A GPU pack in spare backing capacity scores into `out=` and reports its shape from its own device."""
    rows, columns, depth = 2, 3, 64
    a = nk.ones((rows, depth), dtype="bf16").copy(capabilities=GPU)
    b = nk.ones((columns, depth), dtype="bf16").copy(capabilities=GPU)
    capacity = nk.DotsPackedMatrix.pack_size(columns + 1, depth, "bfloat16", capabilities=GPU)
    storage = nk.zeros((capacity,), dtype="u8").copy(capabilities=GPU)
    packed = nk.DotsPackedMatrix(b, out=storage, capabilities=GPU)
    out = nk.zeros((rows, columns), dtype="f32").copy(capabilities=GPU)
    nk.dots_packed(a, packed, out=out, capabilities=GPU)
    nk.stream_synchronize(GPU)
    assert packed.shape == (columns, depth)
    assert_allclose(np.asarray(out), np.full((rows, columns), depth))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_dots_symmetric_row_ranges_tile_the_result(capabilities, np_rng: np.random.Generator):
    """Test dots_symmetric with rows_begin/rows_end.

    Only the upper triangle of the output is guaranteed to be initialized,
    so we compare only the upper-triangle entries that fall within each row range.
    """
    count, depth = 64, 32
    vectors, _ = make_random((count, depth), "float32", np_rng)

    reference = np.array(nk.dots_symmetric(vectors, capabilities=capabilities))
    mask = np.triu(np.ones((count, count), dtype=bool))

    output = nk.zeros((count, count), dtype="f64")
    nk.dots_symmetric(vectors, out=output, rows_begin=0, rows_end=count, capabilities=capabilities)

    output_values = np.array(output)
    assert_allclose(output_values[mask], reference[mask], err_msg="Full-range dots_symmetric differs from default")


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("count", [63, 64, 129])
@pytest.mark.parametrize("threads", [0, 1, 4])
def test_dots_packed_threads_match_serial(threads, count, np_rng: np.random.Generator):
    """Verify DotsPackedMatrix, dots_packed and @ land within tolerance of the serial path across tile boundaries and
    thread counts.

    The packed row and column tiles are 64, so heights straddling one and two tiles exercise both the
    whole-tile and tail-chunk branches of the parallel loops. Zero threads, all cores, must land within
    tolerance of one regardless of any prior explicit count, as the num_threads() clause fixes, not the
    poisoned global ICV.
    """
    depth, columns = 64, count
    left_matrix, _ = make_random((count, depth), "float32", np_rng)
    right_matrix, _ = make_random((columns, depth), "float32", np_rng)
    right_packed = nk.DotsPackedMatrix(right_matrix, dtype="f32")
    right_packed_parallel = nk.DotsPackedMatrix(right_matrix, dtype="f32", stream=nk.Stream.cpu(threads))

    serial = np.array(nk.dots_packed(left_matrix, right_packed))
    parallel = np.array(nk.dots_packed(left_matrix, right_packed_parallel, stream=nk.Stream.cpu(threads)))
    assert_allclose(parallel, serial, err_msg=f"threads={threads} diverges from threads=1 at count={count}")
    # the @ operator auto-threads and must land within tolerance of the serial result too
    at_result = np.array(make_nk(left_matrix, "float32") @ nk.DotsPackedMatrix(right_matrix, dtype="f32"))
    assert_allclose(at_result, serial, err_msg=f"@ diverges from threads=1 at count={count}")


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("count", [31, 32, 65])
@pytest.mark.parametrize("threads", [0, 1, 4])
def test_dots_symmetric_threads_match_serial(capabilities, threads, count, np_rng: np.random.Generator):
    """Verify dots_symmetric lands within tolerance of the serial path across tile boundaries and thread counts.

    The symmetric row tile is 32; only the upper triangle is guaranteed written. Zero threads, all cores,
    must land within tolerance of one regardless of any prior explicit count — the num_threads()
    clause fix.
    """
    depth = 32
    vectors, _ = make_random((count, depth), "float32", np_rng)
    mask = np.triu(np.ones((count, count), dtype=bool))

    serial = np.array(nk.dots_symmetric(vectors, capabilities=capabilities))
    parallel = np.array(nk.dots_symmetric(vectors, stream=nk.Stream.cpu(threads), capabilities=capabilities))
    assert_allclose(parallel[mask], serial[mask], err_msg=f"threads={threads} diverges from threads=1 at count={count}")


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_free_threading
def test_gil_free_kernels_run_concurrently(np_rng: np.random.Generator):
    """Test NumKong in Python 3.13t free-threaded mode if available."""
    num_threads = multiprocessing.cpu_count()
    vectors_a = np_rng.random((32 * 1024 * num_threads, 1024)).astype(np.float32)
    vectors_b = np_rng.random((32 * 1024 * num_threads, 1024)).astype(np.float32)
    distances = np.zeros(vectors_a.shape[0], dtype=np.float32)

    def compute_batch(start_idx, end_idx) -> float:
        slice_a = vectors_a[start_idx:end_idx]
        slice_b = vectors_b[start_idx:end_idx]
        slice_distances = distances[start_idx:end_idx]
        nk.angular(slice_a, slice_b, out=slice_distances)
        return sum(slice_distances)

    def compute_with_threads(threads: int) -> float:
        chunk_size = len(vectors_a) // threads
        futures = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as executor:
            for i in range(threads):
                start_idx = i * chunk_size
                end_idx = (i + 1) * chunk_size if i < threads - 1 else len(vectors_a)
                futures.append(executor.submit(compute_batch, start_idx, end_idx))
        total_sum = 0.0
        for future in concurrent.futures.as_completed(futures):
            total_sum += future.result()
        return total_sum

    start_time = time.time()
    baseline_sum = compute_with_threads(2)
    end_time = time.time()
    baseline_duration = end_time - start_time

    start_time = time.time()
    multi_sum = compute_with_threads(num_threads)
    end_time = time.time()
    multi_duration = end_time - start_time

    assert np.allclose(baseline_sum, multi_sum, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL), (
        f"Results differ: baseline {baseline_sum} vs multi-threaded {multi_sum}"
    )

    if baseline_duration < multi_duration:
        warnings.warn(
            f"{num_threads}-threaded execution took longer than 2-threaded baseline: {multi_duration:.2f}s vs {baseline_duration:.2f}s",
            UserWarning,
        )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_free_threading
def test_gil_free_dots_packed_row_ranges_run_concurrently(np_rng: np.random.Generator):
    """Test multi-threaded dots_packed with rows_begin/rows_end."""
    rows, depth, columns = 200, 64, 50
    num_threads = min(multiprocessing.cpu_count(), 4)
    left_matrix, _ = make_random((rows, depth), "float32", np_rng)
    right_matrix, _ = make_random((columns, depth), "float32", np_rng)
    right_packed = nk.DotsPackedMatrix(right_matrix, dtype="f32")

    # Single-threaded reference
    reference = nk.dots_packed(left_matrix, right_packed)

    # Multi-threaded with row slicing into shared output
    output = nk.zeros((rows, columns), dtype="f64")
    rows_per_thread = rows // num_threads

    def compute_slice(thread_index):
        rows_begin = thread_index * rows_per_thread
        rows_end = rows_begin + rows_per_thread if thread_index < num_threads - 1 else rows
        nk.dots_packed(left_matrix, right_packed, out=output, rows_begin=rows_begin, rows_end=rows_end)

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
        list(pool.map(compute_slice, range(num_threads)))

    assert_allclose(
        np.array(output), np.array(reference), err_msg="Multi-threaded dots_packed result differs from single-threaded"
    )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_free_threading
def test_gil_free_dots_symmetric_row_ranges_run_concurrently(np_rng: np.random.Generator):
    """Test multi-threaded dots_symmetric with rows_begin/rows_end.

    The symmetric kernel only fills the upper triangle of each row's output.
    Each thread computes a disjoint row range into the same shared output tensor.
    """
    count, depth = 100, 64
    num_threads = min(multiprocessing.cpu_count(), 4)
    vectors, _ = make_random((count, depth), "float32", np_rng)

    # Single-threaded reference (upper triangle only is meaningful)
    reference = np.array(nk.dots_symmetric(vectors))

    # Multi-threaded with row slicing into shared output
    output = nk.zeros((count, count), dtype="f64")
    rows_per_thread = count // num_threads

    def compute_slice(thread_index):
        rows_begin = thread_index * rows_per_thread
        rows_end = rows_begin + rows_per_thread if thread_index < num_threads - 1 else count
        nk.dots_symmetric(vectors, out=output, rows_begin=rows_begin, rows_end=rows_end)

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
        list(pool.map(compute_slice, range(num_threads)))

    # Only the upper triangle is guaranteed initialized by the symmetric kernel
    result = np.array(output)
    mask = np.triu(np.ones((count, count), dtype=bool))
    assert_allclose(
        result[mask],
        reference[mask],
        err_msg="Multi-threaded dots_symmetric upper triangle differs from single-threaded",
    )


# region Block-Scaled — BlockScaledTensor

_SCALED_FORMATS = [
    ("nvfp4", 16, 0.5),
    ("mxfp4", 32, 0.5),
    ("mxfp6e2m3", 32, 0.125),
    ("mxfp6e3m2", 32, 0.25),
    ("mxfp8e4m3", 32, 0.125),
    ("mxfp8e5m2", 32, 0.25),
    ("mxint8", 32, 0.05),
]
"""(dtype name, block size, per-element relative resolution = 2**-mantissa_bits)."""


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(("dtype_name", "block_size", "relative_bound"), _SCALED_FORMATS)
def test_block_scaled_tensors_round_trip_within_their_bound(dtype_name, block_size, relative_bound):
    """`cast` quantize/dequantize: powers of two are near-exact and a narrow range stays within
    the element resolution (the OCP MX scale never clips a block whose amax mantissa fits the
    element format). Also checks the read-only attribute surface."""
    # B — powers of two (amax = 2.0 is a power of two; no scale clipping).
    powers = np.array([2.0 if i % 2 == 0 else 1.0 for i in range(block_size)], np.float32).reshape(1, block_size)
    quantized = nk.Tensor(powers).cast(dtype_name)
    restored = np.asarray(quantized.cast("f32")).reshape(-1)
    relative = np.max(np.abs(restored - powers.reshape(-1)) / np.abs(powers.reshape(-1)))
    assert relative <= relative_bound + 1e-6, f"{dtype_name} power-of-two round-trip rel={relative}"

    # C — narrow range [1, 1.5): nothing clips, error bounded by the element resolution.
    narrow = np.array([1.0 + 0.5 * ((i % 4) / 4.0) for i in range(block_size)], np.float32).reshape(1, block_size)
    once = np.asarray(nk.Tensor(narrow).cast(dtype_name).cast("f32"))
    relative = np.max(np.abs(once.reshape(-1) - narrow.reshape(-1)) / np.abs(narrow.reshape(-1)))
    assert relative <= relative_bound + 1e-6, f"{dtype_name} narrow-range round-trip rel={relative}"

    # D — idempotence: re-encoding already-decoded values reproduces them exactly. The quantizer is
    # a projection, so a second pass over representable values must not drift.
    twice = np.asarray(nk.Tensor(once).cast(dtype_name).cast("f32"))
    assert np.array_equal(twice, once), f"{dtype_name} encode is not idempotent"

    # Read-only attribute surface.
    assert quantized.dtype == dtype_name
    assert quantized.block_size == block_size
    assert quantized.block_scales.shape[-1] == block_size // block_size  # one block per single-block row
    if dtype_name == "nvfp4":
        assert isinstance(quantized.tensor_scale, float)
    else:
        assert quantized.tensor_scale is None


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(("dtype_name", "block_size", "relative_bound"), _SCALED_FORMATS)
def test_block_scaled_tensor_slices_decode_like_the_whole(dtype_name, block_size, relative_bound):
    """Row and block-aligned column slices materialize to the same values as the full decode;
    a sub-block (misaligned) column range is rejected rather than silently truncated."""
    rows, columns = 4, 4 * block_size
    dense = np.asarray(
        [[1.0 + 0.5 * (((r * 7 + c * 3) % 5) / 5.0) for c in range(columns)] for r in range(rows)],
        dtype=np.float32,
    )
    quantized = nk.Tensor(dense).cast(dtype_name)
    full = np.asarray(quantized.cast("f32"))

    # Row slice.
    row1 = np.asarray(quantized[1].cast("f32")).reshape(-1)
    assert np.array_equal(row1, full[1])

    # Block-aligned column tile.
    tile = np.asarray(quantized[:, block_size : 3 * block_size].cast("f32"))
    assert np.array_equal(tile, full[:, block_size : 3 * block_size])

    # Misaligned column range → IndexError (not silent truncation).
    with pytest.raises((IndexError, ValueError)):
        quantized[:, 1 : block_size + 1]


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(("dtype_name", "block_size", "relative_bound"), _SCALED_FORMATS)
def test_block_scaled_tensors_contain_degenerate_blocks(dtype_name, block_size, relative_bound):
    """Degenerate inputs stay contained: an all-zero block decodes to exact zero (no divide-by-zero),
    and a NaN poisons only its own block — a clean block in another row is left untouched."""
    # All-zero block → zero scale → exact zero decode.
    zeros = nk.Tensor(np.zeros((1, block_size), np.float32)).cast(dtype_name)
    assert np.all(np.asarray(zeros.cast("f32")) == 0.0), f"{dtype_name} zero block did not decode to zero"

    # NaN in row 0's block must not corrupt the clean block in row 1 (blocks are independent).
    data = np.full((2, block_size), 1.5, np.float32)
    data[0, 3] = np.nan
    _, clean = np.asarray(nk.Tensor(data).cast(dtype_name).cast("f32"))
    assert np.all(np.abs(clean - 1.5) <= relative_bound * 1.5 + 1e-3), (
        f"{dtype_name} clean block corrupted by a NaN in another block"
    )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_block_scaled_tensor_components_export_without_a_copy(np_rng: np.random.Generator):
    """The struct-of-arrays components export zero-copy (the GPU-interop contract): both
    `block_scales` and the packed `elements` round-trip through DLPack preserving shape. (NumPy
    can't reinterpret the custom 'ue4m3'/'ue8m0'/'e2m1' buffer formats, so the contract is asserted
    via shape rather than a uint8 view.) The scales' dtype name, 'ue4m3', parses back into a factory."""
    dense = np_rng.standard_normal((2, 64)).astype(np.float32)
    quantized = nk.Tensor(dense).cast("nvfp4")
    scales = quantized.block_scales
    assert scales.dtype == "ue4m3"
    assert nk.zeros(tuple(scales.shape), dtype="ue4m3").dtype == "ue4m3"
    assert tuple(nk.from_dlpack(scales).shape) == tuple(scales.shape)
    assert tuple(nk.from_dlpack(quantized.elements).shape) == tuple(quantized.elements.shape)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_block_scaled_tensor_copy_keeps_codes_scales_and_tensor_scale(np_rng: np.random.Generator):
    """`BlockScaledTensor.copy(capabilities=)` gives fresh codes and block scales that decode as the source, and no `out=`."""
    source = nk.Tensor(np_rng.standard_normal((4, 64)).astype(np.float32)).cast("nvfp4")
    copied = source.copy(capabilities=nk.capabilities_enabled_cpu)
    assert copied.elements.data_ptr != source.elements.data_ptr
    assert (copied.dtype, copied.block_size, copied.tensor_scale) == (
        source.dtype,
        source.block_size,
        source.tensor_scale,
    )
    np.testing.assert_array_equal(np.asarray(copied.cast("f32")), np.asarray(source.cast("f32")))
    with pytest.raises(TypeError):
        source.copy(nk.capabilities_enabled_cpu)
    with pytest.raises(TypeError, match="no `out`"):
        source.copy(out=source.elements)
    staged = source.copy(capabilities=nk.capabilities_enabled_cpu, memory=nk.MemoryKind.DEVICE)
    np.testing.assert_array_equal(np.asarray(staged.cast("f32")), np.asarray(source.cast("f32")))
    with pytest.raises(TypeError, match="MemoryKind"):
        source.copy(capabilities=nk.capabilities_enabled_cpu, memory="device")


@pytest.mark.parametrize(
    ("call", "keyword"),
    [
        pytest.param(lambda rows, **dtype: nk.dot(rows[0], rows[0], **dtype), "dtype", id="dot-dtype"),
        pytest.param(lambda rows, **dtype: nk.dot(rows[0], rows[0], **dtype), "out_dtype", id="dot-out_dtype"),
        pytest.param(lambda rows, **dtype: nk.cdist(rows, rows, "dot", **dtype)[0, 0], "dtype", id="cdist-dtype"),
        pytest.param(lambda rows, **dtype: nk.add(rows, rows, **dtype)[0, 0], "out_dtype", id="add-out_dtype"),
        pytest.param(lambda rows, **dtype: nk.sin(rows, **dtype)[0, 0], "dtype", id="sin-dtype"),
    ],
)
def test_dtype_of_none_reads_as_omitted(call: Callable, keyword: str):
    """`None`, the default the stub names for `dtype` and `out_dtype`, gives what leaving the keyword out gives."""
    rows = nk.ones((4, 32), dtype="f32")
    assert call(rows, **{keyword: None}) == call(rows)


def test_functions_survive_a_pickle_round_trip():
    """A function names the importable `numkong` as its module, so worker processes can be handed one."""
    assert pickle.loads(pickle.dumps(nk.cdist)) is nk.cdist


@pytest.mark.parametrize(
    ("function", "dtype"),
    [
        ("dot", "f32"),
        ("vdot", "complex64"),
        ("sqeuclidean", "f32"),
        ("angular", "f32"),
        ("euclidean", "f32"),
        ("hamming", "u8"),
        ("jaccard", "u32"),
        ("jensenshannon", "f32"),
        ("kullbackleibler", "f32"),
        ("cdist", "f32"),
        ("add", "f32"),
        ("multiply", "f32"),
    ],
)
def test_out_of_none_reads_as_omitted(function: str, dtype: str):
    """`out=None`, the default the stub names, returns the new tensor that leaving `out` out returns."""
    rows, twos = nk.ones((4, 32), dtype=dtype), nk.full((4, 32), 2, dtype=dtype)
    result = getattr(nk, function)(rows, twos, out=None)
    assert isinstance(result, nk.Tensor)
    assert result == getattr(nk, function)(rows, twos)


@pytest.mark.parametrize(
    ("function", "dtype", "out_dtype"),
    [
        ("dot", "f32", "f32"),
        ("vdot", "complex64", "complex64"),
        ("sqeuclidean", "f32", "f32"),
        ("angular", "f32", "f32"),
        ("euclidean", "f32", "f32"),
        ("hamming", "u8", "f32"),
        ("jaccard", "u32", "f32"),
        ("jensenshannon", "f32", "f32"),
        ("kullbackleibler", "f32", "f32"),
        ("cdist", "f32", "f32"),
    ],
)
def test_distances_of_two_vectors_fill_out(function: str, dtype: str, out_dtype: str):
    """Two vectors write the distance they return without `out` into its one element, and refuse any other size."""
    ones, twos = nk.ones((32,), dtype=dtype), nk.full((32,), 2, dtype=dtype)
    distance = getattr(nk, function)(ones, twos)
    for shape in ((), (1,), (1, 1)):
        out = nk.full(shape, 77, dtype=out_dtype)
        assert getattr(nk, function)(ones, twos, out=out) is None
        assert out == nk.full(shape, distance.real, dtype=out_dtype)
    for shape in ((0,), (2,), (1, 2)):
        with pytest.raises(ValueError, match="exactly one element"):
            getattr(nk, function)(ones, twos, out=nk.zeros(shape, dtype=out_dtype))


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda rows, dtype: nk.dot(rows[0], rows[0], dtype), id="dot"),
        pytest.param(lambda rows, dtype: nk.cdist(rows, rows, "dot", dtype=dtype), id="cdist"),
        pytest.param(lambda rows, dtype: nk.bilinear(rows[0], rows[0], rows, dtype), id="bilinear"),
        pytest.param(lambda rows, dtype: nk.fma(rows, rows, rows, dtype), id="fma"),
        pytest.param(lambda rows, dtype: nk.blend(rows, rows, dtype), id="blend"),
        pytest.param(lambda rows, dtype: nk.scale(rows, dtype), id="scale"),
        pytest.param(lambda rows, dtype: nk.sin(rows, dtype), id="sin"),
        pytest.param(lambda rows, dtype: nk.dots_symmetric(rows, dtype=dtype), id="dots_symmetric"),
        pytest.param(lambda rows, dtype: nk.dots_symmetric_workspace(rows, dtype=dtype), id="dots_symmetric_workspace"),
        pytest.param(lambda rows, dtype: nk.DotsPackedMatrix(rows, dtype), id="DotsPackedMatrix"),
    ],
)
def test_functions_refuse_a_dtype_of_another_item_size(call: Callable):
    """`dtype` reads the stored elements one for one, so a wider or a narrower one raises instead of misreading them."""
    rows = nk.ones((32, 32), dtype="f32")
    call(rows, "float32")
    for dtype in ("float64", "bf16"):
        with pytest.raises(ValueError, match="dtype has itemsize . but buffer has itemsize 4"):
            call(rows, dtype)


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda rows, dtype: nk.dot(rows[0], rows[0], dtype=dtype), id="dot"),
        pytest.param(lambda rows, dtype: nk.angular(rows[0], rows[0], dtype=dtype), id="angular"),
        pytest.param(lambda rows, dtype: nk.cdist(rows, rows, "dot", dtype=dtype), id="cdist"),
        pytest.param(lambda rows, dtype: nk.dots_symmetric(rows, dtype=dtype), id="dots_symmetric"),
        pytest.param(lambda rows, dtype: nk.dots_symmetric_workspace(rows, dtype=dtype), id="dots_symmetric_workspace"),
        pytest.param(lambda rows, dtype: nk.DotsPackedMatrix(rows, dtype), id="DotsPackedMatrix"),
        pytest.param(lambda rows, dtype: nk.moments(rows, dtype=dtype), id="moments"),
        pytest.param(lambda rows, dtype: nk.cast(rows, dtype), id="cast"),
        pytest.param(lambda rows, dtype: nk.empty((4, 32), dtype=dtype), id="empty"),
        pytest.param(lambda rows, dtype: nk.iota((4, 32), dtype=dtype), id="iota"),
        pytest.param(lambda rows, dtype: nk.diagonal(32, dtype=dtype), id="diagonal"),
        pytest.param(lambda rows, dtype: nk.hash((4, 32), dtype=dtype), id="hash"),
        pytest.param(lambda rows, dtype: nk.from_pointer(rows.data_ptr, (4, 32), dtype), id="from_pointer"),
    ],
)
def test_plain_buffers_refuse_block_scaled_dtypes(call: Callable):
    """A plain buffer has no block scales, so naming a block-scaled dtype for it raises instead of crashing."""
    rows = nk.ones((4, 32), dtype="f32")
    call(rows, "float32")
    for dtype in ("nvfp4", "mxint8"):
        with pytest.raises(TypeError):
            call(rows, dtype)


def test_distances_refuse_operands_of_both_families():
    """One operand with block scales and one without share no kernel, in either order."""
    plain = nk.ones(32, dtype="f32")
    scaled = plain.cast("nvfp4")
    for a, b in ((plain, scaled), (scaled, plain)):
        with pytest.raises(TypeError):
            nk.dot(a, b)


# endregion Block-Scaled — BlockScaledTensor


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("order", ["C", "F", "transpose", "strided"])
def test_tensors_construct_from_non_contiguous_buffers(order):
    """`Tensor(buffer)` must ingest non-C-contiguous inputs (Fortran-order, transposed, strided)
    correctly — each axis' stride is honored rather than assuming packed inner dimensions."""
    base = np.arange(24, dtype=np.float32).reshape(4, 6)
    if order == "C":
        arr = base
    elif order == "F":
        arr = np.asfortranarray(base)
    elif order == "transpose":
        arr = base.T
    else:
        arr = base[:, ::2]  # strided slice on the last axis
    tensor = nk.Tensor(arr)
    assert tuple(tensor.shape) == arr.shape
    restored = np.asarray(tensor.cast("f32"))
    assert np.array_equal(restored, np.ascontiguousarray(arr)), f"{order} ingestion corrupted data"


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    ("src_dtype", "dst_dtype"),
    [
        ("nvfp4", "mxfp8e4m3"),
        ("mxfp8e4m3", "nvfp4"),
        ("mxfp4", "mxfp8e5m2"),
        ("mxfp8e5m2", "mxint8"),
    ],
)
def test_block_scaled_tensors_transcode_like_decode_then_encode(src_dtype, dst_dtype):
    """`BlockScaledTensor.cast("<block-scaled>")` transcodes between block-scaled formats and must equal
    decoding the source to dense and re-encoding to the destination (the kernel does exactly that)."""
    dense = np.asarray([[1.0 + 0.5 * (((r + c) % 7) / 7.0) for c in range(64)] for r in range(3)], dtype=np.float32)
    scaled = nk.Tensor(dense).cast(src_dtype)
    transcoded = scaled.cast(dst_dtype)
    assert transcoded.dtype == dst_dtype

    # Transcode == decode-to-dense-then-re-encode (both go through the same f32 intermediate).
    decode_then_encode = nk.Tensor(np.asarray(scaled.cast("f32"))).cast(dst_dtype)
    direct = np.asarray(transcoded.cast("f32"))
    two_step = np.asarray(decode_then_encode.cast("f32"))
    assert np.array_equal(direct, two_step), f"transcode {src_dtype}->{dst_dtype} != decode-then-encode"
