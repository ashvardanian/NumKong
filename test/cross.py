#!/usr/bin/env python3
"""Test batch distance operations: nk.dots_symmetric, nk.dots_packed, nk.cdist.

Covers: float64, float32, float16, bfloat16, e4m3, e5m2, e2m3, e2m1, e3m2, int8, uint8, complex64, complex128.
Baselines: high-precision Decimal matrix multiplication, NumPy matmul.
Matches C++ suite: test/cross_*.cpp.
Run: python -m pytest test/cross.py

File: test/cross.py
Author: Ash Vardanian
Date: February 27, 2026
"""

from collections.abc import Callable

import pytest
from base import (
    GPU,
    NATIVE_COMPUTE_DTYPE,
    NUMKONG_ATOL,
    NUMKONG_RTOL,
    PACKING_GRANULARITY,
    SETTINGS,
    assert_allclose,
    collect_errors,
    make_nk,
    make_random,
    numpy_available,
    precise_decimal,
    requires_cuda_or_rocm,
    round_up_to,
    scipy_available,
    timed_call,
    tolerances_for_dtype,
)
from each import BINDING_SWEEP_DTYPES, assert_refused_or_matching, random_pool, random_view

import numkong as nk


if numpy_available:
    import numpy as np
if scipy_available:
    import scipy.spatial.distance as spd


def baseline_dots_symmetric(vectors, dtype=None):
    """Gram matrix of `vectors` in NumPy, the reference for `dots_symmetric`."""
    return vectors @ vectors.T


def baseline_dots_packed(left, right, dtype=None):
    """Every row of `left` dotted with every row of `right` in NumPy, the reference for `dots_packed`."""
    return left @ right.T


def precise_matmul(left, right_transposed, dtype=None):
    """High-precision left @ right_transposedᵀ via Decimal. Returns 2D numpy array."""
    with precise_decimal(dtype) as (upcast, _sqrt, _ln):
        rows, _depth = left.shape
        columns = right_transposed.shape[0]
        result = np.empty((rows, columns), dtype=np.float64)
        right_rows = [[upcast(x) for x in right_transposed[col]] for col in range(columns)]
        for row in range(rows):
            left_values = [upcast(x) for x in left[row]]
            for col in range(columns):
                result[row, col] = float(
                    sum(left_value * right_value for left_value, right_value in zip(left_values, right_rows[col]))
                )
        return result


def precise_dots_symmetric(vectors, dtype=None):
    """High-precision vectors @ vectors.T via Decimal."""
    return precise_matmul(vectors, vectors, dtype=dtype)


def precise_dots_packed(left, right, dtype=None):
    """High-precision left @ right.T via Decimal."""
    return precise_matmul(left, right, dtype=dtype)


KERNELS_CROSS: dict[str, tuple[Callable | None, Callable, Callable]] = {
    "dots_symmetric": (baseline_dots_symmetric, nk.dots_symmetric, precise_dots_symmetric),
    "dots_packed": (baseline_dots_packed, nk.dots_packed, precise_dots_packed),
}


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
@pytest.mark.parametrize("ndim", SETTINGS.dims)
def test_sqeuclidean_broadcasts_batches_strides_and_out_dtypes(
    capabilities, ndim: int, dtype: str, np_rng: np.random.Generator
):
    """Batch sqeuclidean with NxD-vs-NxD, NxD-vs-1xD, strided, transposed, and out_dtype scenarios."""

    # NxD vs NxD
    a_matrix, _ = make_random((10, ndim), dtype, np_rng)
    b_matrix, _ = make_random((10, ndim), dtype, np_rng)
    expected_distances = [spd.sqeuclidean(a_matrix[i], b_matrix[i]) for i in range(10)]
    simd_distances = np.array(nk.sqeuclidean(a_matrix, b_matrix, capabilities=capabilities)).astype(np.float64)
    assert_allclose(simd_distances, expected_distances, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # NxD vs 1xD
    b_matrix, _ = make_random((1, ndim), dtype, np_rng)
    expected_distances = [spd.sqeuclidean(a_matrix[i], b_matrix[0]) for i in range(10)]
    simd_distances = np.array(nk.sqeuclidean(a_matrix, b_matrix, capabilities=capabilities)).astype(np.float64)
    assert_allclose(simd_distances, expected_distances, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # 1xD vs NxD
    a_matrix, _ = make_random((1, ndim), dtype, np_rng)
    b_matrix, _ = make_random((10, ndim), dtype, np_rng)
    expected_distances = [spd.sqeuclidean(a_matrix[0], b_matrix[i]) for i in range(10)]
    simd_distances = np.array(nk.sqeuclidean(a_matrix, b_matrix, capabilities=capabilities)).astype(np.float64)
    assert_allclose(simd_distances, expected_distances, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # NxD vs D (1D)
    a_matrix, _ = make_random((10, ndim), dtype, np_rng)
    b_matrix, _ = make_random((ndim), dtype, np_rng)
    expected_distances = [spd.sqeuclidean(a_matrix[i], b_matrix) for i in range(10)]
    simd_distances = np.array(nk.sqeuclidean(a_matrix, b_matrix, capabilities=capabilities)).astype(np.float64)
    assert_allclose(simd_distances, expected_distances, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # D (1D) vs NxD
    b_matrix, _ = make_random((10, ndim), dtype, np_rng)
    a_matrix, _ = make_random((ndim), dtype, np_rng)
    expected_distances = [spd.sqeuclidean(b_matrix[i], a_matrix) for i in range(10)]
    simd_distances = np.array(nk.sqeuclidean(b_matrix, a_matrix, capabilities=capabilities)).astype(np.float64)
    assert_allclose(simd_distances, expected_distances, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Strided slices of bigger matrices
    a_matrix_extended, _ = make_random((10, ndim + 11), dtype, np_rng)
    b_matrix_extended, _ = make_random((10, ndim + 13), dtype, np_rng)
    a_matrix = a_matrix_extended[:, 1 : 1 + ndim]
    b_matrix = b_matrix_extended[:, 3 : 3 + ndim]
    assert a_matrix.base is a_matrix_extended
    assert b_matrix.base is b_matrix_extended
    assert a_matrix.__array_interface__["strides"] is not None
    assert b_matrix.__array_interface__["strides"] is not None
    expected_distances = [spd.sqeuclidean(a_matrix[i], b_matrix[i]) for i in range(10)]
    simd_distances = np.array(nk.sqeuclidean(a_matrix, b_matrix, capabilities=capabilities)).astype(np.float64)
    assert_allclose(simd_distances, expected_distances, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Transposed matrix
    a_matrix, _ = make_random((10, ndim), dtype, np_rng)
    b_transposed, _ = make_random((ndim, 10), dtype, np_rng)
    b_matrix = np.ascontiguousarray(b_transposed.T)
    expected_distances = [spd.sqeuclidean(a_matrix[i], b_matrix[i]) for i in range(10)]
    simd_distances = np.array(nk.sqeuclidean(a_matrix, b_matrix, capabilities=capabilities)).astype(np.float64)
    assert_allclose(simd_distances, expected_distances, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Different output type
    a_matrix, _ = make_random((10, ndim), dtype, np_rng)
    b_matrix, _ = make_random((10, ndim), dtype, np_rng)
    expected_distances = np.array([spd.sqeuclidean(a_matrix[i], b_matrix[i]) for i in range(10)]).astype(np.float32)
    simd_distances = np.array(nk.sqeuclidean(a_matrix, b_matrix, out_dtype="f32", capabilities=capabilities))
    assert_allclose(simd_distances, expected_distances, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)
    assert simd_distances.dtype == expected_distances.dtype

    # Supplied output buffer
    a_matrix, _ = make_random((10, ndim), dtype, np_rng)
    b_matrix, _ = make_random((10, ndim), dtype, np_rng)
    expected_distances = np.array([spd.sqeuclidean(a_matrix[i], b_matrix[i]) for i in range(10)]).astype(np.float32)
    output_buffer = np.zeros(10, dtype=np.float32)
    assert nk.sqeuclidean(a_matrix, b_matrix, out=output_buffer, capabilities=capabilities) is None
    assert_allclose(output_buffer, expected_distances, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)
    assert output_buffer.dtype == expected_distances.dtype


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.reduced_repetitions)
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
        "e2m1",
        "int8",
        "uint8",
    ],
)
@pytest.mark.parametrize("depth", SETTINGS.dims_depth)
@pytest.mark.parametrize("count", SETTINGS.dims_height)
def test_dots_symmetric_matches_the_precise_upper_triangle(
    stats, capabilities, count: int, depth: int, dtype: str, np_rng: np.random.Generator
):
    """Test nk.dots_symmetric against high-precision matmul (upper triangle)."""

    depth = round_up_to(depth, PACKING_GRANULARITY.get(dtype, 1))
    baseline_kernel, simd_kernel, precise_kernel = KERNELS_CROSS["dots_symmetric"]
    atol, rtol = tolerances_for_dtype(dtype)
    vectors_raw, vectors_baseline = make_random((count, depth), dtype, np_rng)

    accurate_ns, accurate = timed_call(precise_kernel or baseline_kernel, vectors_baseline, dtype=dtype)

    native_dt = NATIVE_COMPUTE_DTYPE.get(dtype, np.float64)
    expected_ns, expected = timed_call(baseline_kernel, vectors_baseline.astype(native_dt))

    result_ns, result = timed_call(simd_kernel, vectors_raw, dtype=dtype, capabilities=capabilities)
    result = np.asarray(result)

    mask = np.triu(np.ones((count, count), dtype=bool))
    assert_allclose(result[mask], accurate[mask], atol=atol, rtol=rtol)

    # A packed Tensor counts logical dimensions and must match its raw-byte twin
    if dtype in PACKING_GRANULARITY:
        vectors_tensor = make_nk(vectors_raw, dtype)
        assert vectors_tensor.shape == (count, depth)
        tensor_result = np.asarray(simd_kernel(vectors_tensor, capabilities=capabilities))
        assert_allclose(
            tensor_result[mask],
            result[mask],
            atol=1e-10,
            rtol=1e-10,
        )

    # out= must match the allocated result (upper triangle)
    out_dtype = str(result.dtype)  # kernel output dtype depends on input
    out = nk.zeros((count, count), dtype=out_dtype)
    assert nk.dots_symmetric_workspace(vectors_raw, dtype=dtype, capabilities=capabilities) == ((0, 0, 0), (0, 0, 0))
    simd_kernel(vectors_raw, dtype=dtype, out=out, workspace=bytearray(1), capabilities=capabilities)
    out_values = np.asarray(out)
    assert_allclose(out_values[mask], result[mask], atol=1e-10, rtol=1e-10)

    collect_errors(
        "dots_symmetric",
        count * depth,
        dtype,
        accurate[mask],
        accurate_ns,
        expected[mask],
        expected_ns,
        result[mask],
        result_ns,
        stats,
        capability=capabilities.name.lower().replace("|", "+"),
    )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
def test_hammings_symmetric_matches_pairwise_hamming(capabilities, np_rng: np.random.Generator):
    """Test nk.hammings_symmetric against pairwise Hamming (upper triangle)."""
    count, bit_depth = 16, 128
    bits = np_rng.integers(2, size=(count, bit_depth)).astype(np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="little")

    result = np.asarray(nk.hammings_symmetric(packed, dtype="u1", capabilities=capabilities))

    mask = np.triu(np.ones((count, count), dtype=bool))
    expected = np.zeros((count, count), dtype=np.float64)
    for i in range(count):
        for j in range(i, count):
            expected[i, j] = np.logical_xor(bits[i], bits[j]).sum()

    assert_allclose(result[mask], expected[mask], atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.repeat(SETTINGS.reduced_repetitions)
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
        "e2m1",
        "int8",
        "uint8",
    ],
)
@pytest.mark.parametrize("rows", SETTINGS.dims_height)
@pytest.mark.parametrize("columns", SETTINGS.dims_width)
@pytest.mark.parametrize("depth", SETTINGS.dims_depth)
def test_dots_packed_matches_the_precise_matmul(
    stats, rows: int, columns: int, depth: int, dtype: str, np_rng: np.random.Generator
):
    """Test DotsPackedMatrix + dots_packed against high-precision matmul."""

    depth = round_up_to(depth, PACKING_GRANULARITY.get(dtype, 1))
    _, _, precise_kernel = KERNELS_CROSS["dots_packed"]
    atol, rtol = tolerances_for_dtype(dtype)
    a_raw, a_baseline = make_random((rows, depth), dtype, np_rng)
    b_raw, b_baseline = make_random((columns, depth), dtype, np_rng)

    # SIMD path — wrap in nk.Tensor so dots_packed can infer dtype; packed Tensors count logical dimensions
    a_tensor, b_tensor = make_nk(a_raw, dtype), make_nk(b_raw, dtype)
    assert a_tensor.shape == (rows, depth)
    assert b_tensor.shape == (columns, depth)
    b_packed = nk.DotsPackedMatrix(b_tensor, dtype=dtype)
    assert b_packed.shape == (columns, depth)
    result_ns, result = timed_call(nk.dots_packed, a_tensor, b_packed)
    result = np.asarray(result)

    accurate_ns, accurate = timed_call(precise_kernel, a_baseline, b_baseline, dtype=dtype)

    native_dt = NATIVE_COMPUTE_DTYPE.get(dtype, np.float64)
    expected_ns, expected = timed_call(baseline_dots_packed, a_baseline.astype(native_dt), b_baseline.astype(native_dt))

    assert_allclose(result, accurate, atol=atol, rtol=rtol)

    # out= must match the allocated result
    out_dtype = str(result.dtype)  # kernel output dtype depends on input
    out = nk.zeros((rows, columns), dtype=out_dtype)
    workspace = nk.dots_packed_workspace(a_tensor, b_packed, columns=out.shape[1])
    assert isinstance(workspace, nk.Workspace)
    assert isinstance(workspace.device, nk.WorkspaceShape)
    assert workspace == ((0, 0, 0), (0, 0, 0))
    nk.dots_packed(a_tensor, b_packed, out=out, workspace=bytearray(1))
    assert_allclose(np.asarray(out), result, atol=1e-10, rtol=1e-10)

    collect_errors(
        "dots_packed",
        rows * depth,
        dtype,
        accurate,
        accurate_ns,
        expected,
        expected_ns,
        result,
        result_ns,
        stats,
        capability="default",
    )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize(
    ("rows", "columns", "depth"),
    [(5, 7, 33), (70, 100, 300), (70, 4100, 40), (5, 131080, 8), (4, 0, 9), (0, 5, 7), (4, 5, 0)],
)
def test_dots_packed_gradients_match_the_float64_reference(dtype, rows, columns, depth, np_rng: np.random.Generator):
    """For c = a @ b.T: dA through a transposed pack of b and dB side by side in column slices of one
    buffer, dB within the float32 accumulation bound on any thread count, and slices that share a
    column refused."""
    a_raw, a_base = make_random((rows, depth), dtype, np_rng)
    b_raw, b_base = make_random((columns, depth), dtype, np_rng)
    c_gradient = np_rng.standard_normal((rows, columns)).astype(np.float32)
    b_transposed = nk.DotsPackedMatrix.transposed(make_nk(b_raw, dtype))
    assert b_transposed.shape == (depth, columns)

    fused = np.full((max(rows, columns), 2 * depth + 3), np.nan, dtype=np.float32)
    workspace = nk.dots_packed_gradients_workspace(make_nk(a_raw, dtype), b_transposed, stream=nk.Stream.cpu(3))
    assert workspace == ((0, 0, 0), (0, 0, 0))
    a_gradient, b_gradient = nk.dots_packed_gradients(
        make_nk(a_raw, dtype),
        b_transposed,
        c_gradient,
        a_gradient=fused[:rows, :depth],
        b_gradient=fused[:columns, depth : 2 * depth],
        workspace=bytearray(1),
        stream=nk.Stream.cpu(3),
    )
    if rows and columns and depth:
        with pytest.raises(ValueError):
            nk.dots_packed_gradients(
                make_nk(a_raw, dtype),
                b_transposed,
                c_gradient,
                a_gradient=fused[:rows, :depth],
                b_gradient=fused[:columns, depth - 1 : 2 * depth - 1],
            )
    # dA multiplies c_gradient narrowed into the dtype of a, so the reference narrows it too
    c_narrowed = np.asarray(nk.Tensor(c_gradient).cast(dtype).cast("f32"), dtype=np.float64)
    b_wide = np.asarray(b_base, dtype=np.float64)
    expected_a = c_narrowed @ b_wide
    # Each dA value sums `columns` float32 terms, rounding in proportion to their summed magnitudes
    accumulation = 2.0**-22 * (np.abs(c_narrowed) @ np.abs(b_wide))
    assert np.all(np.abs(fused[:rows, :depth] - expected_a) <= 1e-3 + 1e-4 * np.abs(expected_a) + accumulation)

    # Every dB value sums its rows in order in float32, so any thread count stays in the same bound
    a_wide, c_wide = np.asarray(a_base, dtype=np.float64), c_gradient.astype(np.float64)
    magnitude = np.abs(c_wide).T @ np.abs(a_wide)
    expected_b, bound = c_wide.T @ a_wide, (rows + 2) * 2.0**-22 * magnitude + (rows + 1) * 2.0**-150
    _, b_gradient_one_thread = nk.dots_packed_gradients(make_nk(a_raw, dtype), b_transposed, c_gradient)
    assert np.all(np.abs(np.asarray(b_gradient) - expected_b) <= bound)
    assert np.all(np.abs(np.asarray(b_gradient_one_thread) - expected_b) <= bound)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_cuda_or_rocm
def test_gpu_dots_score_alike_on_a_caller_workspace_and_their_own(np_rng: np.random.Generator):
    """GPU float64 products score alike in a caller workspace and their own, and refuse a short one."""
    rows, columns, depth = 3, 4, 8192
    a = nk.Tensor(np_rng.standard_normal((rows, depth)))
    b = nk.Tensor(np_rng.standard_normal((columns, depth)))
    a_gpu = a.copy(capabilities=GPU)
    storage = nk.zeros((nk.DotsPackedMatrix.pack_size(columns, depth, "float64", capabilities=GPU),), dtype="u8")
    packed = nk.DotsPackedMatrix(b.copy(capabilities=GPU), out=storage.copy(capabilities=GPU), capabilities=GPU)
    sizes = {"columns": columns}  # a GPU query never reads the device pack
    calls = [
        (nk.dots_packed(a, nk.DotsPackedMatrix(b)), nk.dots_packed_workspace, nk.dots_packed, (a_gpu, packed), sizes),
        (
            nk.angulars_packed(a, nk.DotsPackedMatrix(b)),
            nk.angulars_packed_workspace,
            nk.angulars_packed,
            (a_gpu, packed),
            sizes,
        ),
        (nk.dots_symmetric(a), nk.dots_symmetric_workspace, nk.dots_symmetric, (a_gpu,), {}),
    ]
    for expected, query, kernel, operands, keywords in calls:
        workspace = query(*operands, capabilities=GPU, **keywords)
        if keywords:
            with pytest.raises(ValueError, match="columns="):
                query(*operands, capabilities=GPU)
        scratch = nk.zeros((max(workspace.device.fastest_bytes, 1),), dtype="u8").copy(capabilities=GPU)
        outs = [nk.zeros(expected.shape, dtype=expected.dtype).copy(capabilities=GPU) for _ in range(2)]
        kernel(*operands, out=outs[0], workspace=scratch, capabilities=GPU)
        kernel(*operands, out=outs[1], capabilities=GPU)
        if workspace.device.smallest_bytes:
            short = nk.zeros((workspace.device.smallest_bytes - 1,), dtype="u8").copy(capabilities=GPU)
            with pytest.raises(ValueError, match="workspace needs at least"):
                kernel(*operands, out=outs[0], workspace=short, capabilities=GPU)
        nk.stream_synchronize(GPU)
        # A symmetric kernel fills the upper triangle alone
        keep = np.triu if kernel is nk.dots_symmetric else np.asarray
        for out in outs:
            assert_allclose(keep(np.asarray(out)), keep(np.asarray(expected)), atol=1e-9, rtol=1e-9)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_cuda_or_rocm
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize(("columns", "padding"), [(100, 0), (96, 0), (96, 3)])
def test_gpu_dots_packed_gradients_match_the_cpu(dtype, columns, padding, np_rng: np.random.Generator):
    """GPU gradients agree with the CPU on contiguous and strided dC, in a caller workspace and their
    own, with dA still dots_packed of a narrowed dC that leaves the dtype, and need both outputs."""
    rows, depth = 70, 90
    a = make_nk(make_random((rows, depth), dtype, np_rng)[0], dtype)
    b = make_nk(make_random((columns, depth), dtype, np_rng)[0], dtype)
    wide = np_rng.standard_normal((rows, columns + padding)).astype(np.float32)
    wide[3, 5] = 3.4028235e38
    expected = nk.dots_packed_gradients(a, nk.DotsPackedMatrix.transposed(b), wide[:, :columns])

    a_gpu, b_gpu, c_gpu = (x.copy(capabilities=GPU) for x in (a, b, nk.Tensor(wide)))
    storage = nk.zeros((nk.DotsPackedMatrix.pack_size(depth, columns, dtype, capabilities=GPU),), dtype="u8")
    packed = nk.DotsPackedMatrix.transposed(b_gpu, out=storage.copy(capabilities=GPU), capabilities=GPU)
    with pytest.raises(nk.MissingKernelError):
        nk.dots_packed_gradients_workspace(a_gpu, packed)
    with pytest.raises(ValueError, match="columns="):
        nk.dots_packed_gradients_workspace(a_gpu, packed, capabilities=GPU)
    with pytest.raises(ValueError, match="out="):
        nk.dots_packed_gradients(a_gpu, packed, c_gpu[:, :columns], capabilities=GPU)
    needed = nk.dots_packed_gradients_workspace(a_gpu, packed, columns=columns, capabilities=GPU).device
    for scratch in (None, nk.zeros((needed.fastest_bytes,), dtype="u8").copy(capabilities=GPU)):
        outs = [nk.zeros(x.shape, dtype="f32").copy(capabilities=GPU) for x in expected]
        nk.dots_packed_gradients(
            a_gpu,
            packed,
            c_gpu[:, :columns],
            a_gradient=outs[0],
            b_gradient=outs[1],
            workspace=scratch,
            capabilities=GPU,
        )
        nk.stream_synchronize(GPU)
        for out, reference in zip(outs, expected):
            assert_allclose(np.asarray(out), np.asarray(reference), atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_dots_packed_gradients_take_dots_packed_of_the_narrowed_gradient(dtype):
    """The gradient of a is dots_packed of the narrowed c_gradient bit for bit, even out of range."""
    extreme = 3.4028235e38 if dtype == "bfloat16" else 65536.0
    cases = [
        ([[extreme, 1.0]], [[1.0, 0.0], [0.0, 1.0]]),
        ([[np.inf, -extreme]], [[1.0, 0.0], [1.0, 0.0]]),
        ([[extreme, 1.0]], [[0.0, 1.0], [np.inf, -np.inf]]),
        ([[1.0, 65536.0]], [[np.inf, 0.0], [0.0, 1.0]]),
    ]
    for gradients, weights_values in cases:
        c_gradient = np.array(gradients, dtype=np.float32)
        weights = nk.Tensor(np.array(weights_values, dtype=np.float32)).cast(dtype)
        packed = nk.DotsPackedMatrix.transposed(weights)
        a_gradient, _ = nk.dots_packed_gradients(nk.zeros((1, 2), dtype=dtype), packed, c_gradient)
        expected = nk.dots_packed(nk.Tensor(c_gradient).cast(dtype), packed)
        np.testing.assert_array_equal(np.asarray(a_gradient), np.asarray(expected))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_dots_packed_gradients_refuse_misaligned_and_read_only_outputs():
    """Outputs one byte off their float32 alignment, or read-only, are refused before any kernel runs."""
    a = nk.zeros((4, 8), dtype="f16")
    packed = nk.DotsPackedMatrix.transposed(nk.zeros((8, 5), dtype="f16"))
    c_gradient = np.zeros((4, 5), dtype=np.float32)
    storage = np.zeros(4 * 8 * 4 + 1, dtype=np.uint8)
    shifted = np.ndarray((4, 8), dtype=np.float32, buffer=storage, offset=1)
    read_only = np.zeros((4, 8), dtype=np.float32)
    read_only.flags.writeable = False
    for a_gradient in (shifted, read_only):
        with pytest.raises((ValueError, BufferError)):
            nk.dots_packed_gradients(a, packed, c_gradient, a_gradient=a_gradient)


def test_dots_packs_refuse_block_scaled_dtypes_over_bytes():
    """Bytes carry no block scales for the packing kernel to read, so naming a block-scaled dtype raises."""
    with pytest.raises(TypeError, match="no block scales"):
        nk.DotsPackedMatrix(nk.ones((16, 16), dtype="u8"), "nvfp4")


def test_symmetric_row_bounds_of_none_read_as_omitted():
    """`None`, the default of `rows_begin` and `rows_end`, covers every row as leaving them out does."""
    rows, bounded, omitted = nk.ones((4, 32), dtype="f32"), nk.zeros((4, 4), dtype="f64"), nk.zeros((4, 4), dtype="f64")
    nk.dots_symmetric(rows, out=bounded, rows_begin=None, rows_end=None)
    assert bounded == nk.dots_symmetric(rows, out=omitted)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
def test_transposed_pack_multiplies_like_a_pack_of_the_copy(dtype, np_rng: np.random.Generator):
    """DotsPackedMatrix.transposed(w) packs the same values as DotsPackedMatrix of the contiguous w.T copy."""
    a_raw, _ = make_random((6, 40), dtype, np_rng)
    w_raw, _ = make_random((40, 24), dtype, np_rng)
    a = make_nk(a_raw, dtype)
    direct = nk.DotsPackedMatrix.transposed(make_nk(w_raw, dtype))
    copied = nk.DotsPackedMatrix(make_nk(np.ascontiguousarray(w_raw.T), dtype))
    assert_allclose(
        np.asarray(nk.dots_packed(a, direct)),
        np.asarray(nk.dots_packed(a, copied)),
    )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
def test_dots_packs_infer_the_input_dtype(dtype, np_rng: np.random.Generator):
    """DotsPackedMatrix() without explicit dtype should infer from the input array."""
    rows, columns, depth = 4, 8, 32
    a, _ = make_random((rows, depth), dtype, np_rng)
    b, _ = make_random((columns, depth), dtype, np_rng)

    packed = nk.DotsPackedMatrix(b)
    assert nk.DotsPackedMatrix(b, dtype=None).dtype == packed.dtype
    result = np.asarray(nk.dots_packed(a, packed))

    expected = a.astype(np.float64) @ b.astype(np.float64).T
    assert_allclose(result, expected)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_assign_refills_the_memory_of_its_pack(np_rng: np.random.Generator):
    """assign answers for the new matrix from the bytes the pack was made with, which live inside the object,
    and refuses a matrix they do not fit."""
    a, _ = make_random((4, 32), "float32", np_rng)
    first, _ = make_random((8, 32), "float32", np_rng)
    second, _ = make_random((8, 32), "float32", np_rng)
    packed = nk.DotsPackedMatrix(first)
    address, nbytes = id(packed), packed.nbytes
    assert packed.assign(second) is None
    assert (id(packed), packed.nbytes) == (address, nbytes)
    assert_allclose(np.asarray(nk.dots_packed(a, packed)), a.astype(np.float64) @ second.astype(np.float64).T)
    with pytest.raises(ValueError, match="the pack holds"):
        packed.assign(np.zeros((80, 32), dtype=np.float32))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_matmul_operator_multiplies_by_a_packed_matrix(np_rng: np.random.Generator):
    """Tensor @ DotsPackedMatrix uses the default capabilities."""
    rows, columns, depth = 8, 16, 64
    a_matrix, _ = make_random((rows, depth), "float32", np_rng)
    b_matrix, _ = make_random((columns, depth), "float32", np_rng)

    a_tensor = nk.zeros((rows, depth), dtype="f32")
    a_tensor_view = np.asarray(a_tensor)
    np.copyto(a_tensor_view, a_matrix)

    b_packed = nk.DotsPackedMatrix(b_matrix, dtype="f32")
    assert isinstance(b_packed, nk.DotsPackedMatrix)
    result = np.asarray(a_tensor @ b_packed)
    with pytest.raises(ValueError, match="unexpected dimensions"):
        nk.dots_packed(a_tensor, b_packed, out=nk.zeros((rows, columns - 1), dtype=result.dtype.name))
    expected = a_matrix @ b_matrix.T

    assert_allclose(result, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
def test_hammings_packed_matches_pairwise_hamming(np_rng: np.random.Generator):
    """Test a uint1 DotsPackedMatrix + hammings_packed against pairwise Hamming."""
    num_rows_a, num_rows_b, bit_depth = 8, 16, 128
    a_bits = np_rng.integers(2, size=(num_rows_a, bit_depth)).astype(np.uint8)
    b_bits = np_rng.integers(2, size=(num_rows_b, bit_depth)).astype(np.uint8)
    a_packed = np.packbits(a_bits, axis=1, bitorder="little")
    b_packed_raw = np.packbits(b_bits, axis=1, bitorder="little")

    b_packed = nk.DotsPackedMatrix(b_packed_raw, dtype="u1")
    result = np.asarray(nk.hammings_packed(a_packed, b_packed))

    expected = np.zeros((num_rows_a, num_rows_b), dtype=np.float64)
    for i in range(num_rows_a):
        for j in range(num_rows_b):
            expected[i, j] = np.logical_xor(a_bits[i], b_bits[j]).sum()

    assert_allclose(result, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.parametrize("metric", ["angular", "euclidean"])
def test_spatials_packed_match_scipy_cdist(metric: str, np_rng: np.random.Generator):
    """Test DotsPackedMatrix + angulars/euclideans_packed against SciPy cdist."""
    num_rows_a, num_rows_b, depth = 8, 16, 64
    a, _ = make_random((num_rows_a, depth), "float32", np_rng)
    b, _ = make_random((num_rows_b, depth), "float32", np_rng)

    b_packed = nk.DotsPackedMatrix(b, dtype="f32")
    if metric == "angular":
        result = np.asarray(nk.angulars_packed(a, b_packed))
        expected = spd.cdist(a, b, "cosine")
    else:
        result = np.asarray(nk.euclideans_packed(a, b_packed))
        expected = spd.cdist(a, b, "euclidean")

    assert_allclose(result, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.parametrize("metric", ["angular", "euclidean"])
def test_spatials_symmetric_match_scipy_cdist(capabilities, metric: str, np_rng: np.random.Generator):
    """Test angulars/euclideans_symmetric against SciPy cdist (upper triangle)."""
    num_rows, depth = 16, 64
    vectors, _ = make_random((num_rows, depth), "float32", np_rng)

    if metric == "angular":
        result = np.asarray(nk.angulars_symmetric(vectors, dtype="f32", capabilities=capabilities))
        expected = spd.cdist(vectors, vectors, "cosine")
    else:
        result = np.asarray(nk.euclideans_symmetric(vectors, dtype="f32", capabilities=capabilities))
        expected = spd.cdist(vectors, vectors, "euclidean")

    mask = np.triu(np.ones((num_rows, num_rows), dtype=bool))
    assert_allclose(result[mask], expected[mask], atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
def test_jaccards_packed_match_scipy_cdist(np_rng: np.random.Generator):
    """Test a uint1 DotsPackedMatrix + jaccards_packed against SciPy cdist."""
    num_rows_a, num_rows_b, bit_depth = 8, 16, 128
    a_bits = np_rng.integers(2, size=(num_rows_a, bit_depth)).astype(np.uint8)
    b_bits = np_rng.integers(2, size=(num_rows_b, bit_depth)).astype(np.uint8)
    a_packed = np.packbits(a_bits, axis=1, bitorder="little")
    b_packed_raw = np.packbits(b_bits, axis=1, bitorder="little")

    b_packed = nk.DotsPackedMatrix(b_packed_raw, dtype="u1")
    result = np.asarray(nk.jaccards_packed(a_packed, b_packed))
    expected = spd.cdist(a_bits, b_bits, "jaccard")

    assert_allclose(result, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
def test_jaccards_symmetric_match_scipy_cdist(capabilities, np_rng: np.random.Generator):
    """Test jaccards_symmetric against SciPy cdist (upper triangle)."""
    num_rows, bit_depth = 16, 128
    bits = np_rng.integers(2, size=(num_rows, bit_depth)).astype(np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="little")

    result = np.asarray(nk.jaccards_symmetric(packed, dtype="u1", capabilities=capabilities))
    expected = spd.cdist(bits, bits, "jaccard")

    mask = np.triu(np.ones((num_rows, num_rows), dtype=bool))
    assert_allclose(result[mask], expected[mask], atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_packed_kernels_refuse_another_familys_pack(np_rng: np.random.Generator):
    """New packed APIs should enforce the expected packer family."""
    a_float, _ = make_random((4, 8), "float32", np_rng)
    b_float, _ = make_random((5, 8), "float32", np_rng)
    dots_packed = nk.DotsPackedMatrix(b_float, dtype="f32")

    bits = np_rng.integers(2, size=(5, 64)).astype(np.uint8)
    hamming_packed = nk.DotsPackedMatrix(np.packbits(bits, axis=1, bitorder="little"), dtype="u1")
    assert hamming_packed.shape == bits.shape

    with pytest.raises(TypeError):
        nk.jaccards_packed(
            np.packbits(np_rng.integers(2, size=(4, 64)).astype(np.uint8), axis=1, bitorder="little"), dots_packed
        )
    with pytest.raises(TypeError):
        nk.angulars_packed(a_float, hamming_packed)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("seed", range(200))
@pytest.mark.parametrize("verb", ["dots_packed", "dots_pack_transposed", "dots_packed_gradients"])
def test_dots_verbs_refuse_or_match_over_random_views(verb: str, seed: int):
    """Random views over shared allocations, as in the training verbs' sweep, for A, B, the gradient of C and
    every output: each dots verb refuses them with a documented exception type or matches the float64 product
    of the inputs as they were before the call."""
    rng = np.random.default_rng(seed)
    gradients = verb == "dots_packed_gradients"
    dtype = str(rng.choice(("float16",) * 5 + ("float32", "float64") if gradients else BINDING_SWEEP_DTYPES))
    pool = random_pool(rng, dtype)
    floats = pool if dtype == "float32" else random_pool(rng, "float32")
    rows, columns, depth = (int(rng.choice(extents)) for extents in ([0, 1, 3, 7], [0, 1, 5, 16], [0, 1, 8, 33]))
    a = random_view(rng, pool, rows, depth)
    transposed = verb != "dots_packed"
    b = random_view(rng, pool, depth, columns) if transposed else random_view(rng, pool, columns, depth)
    pack = lambda: (nk.DotsPackedMatrix.transposed if transposed else nk.DotsPackedMatrix)(b)
    if gradients:
        c_gradient = random_view(rng, floats, rows, columns)
        a_gradient, b_gradient = random_view(rng, floats, rows, depth), random_view(rng, floats, columns, depth)
        assert_refused_or_matching(
            lambda: nk.dots_packed_gradients(a, pack(), c_gradient, a_gradient=a_gradient, b_gradient=b_gradient),
            [a, b, c_gradient],
            lambda a, b, c_gradient: [c_gradient @ b.T, c_gradient.T @ a],
            lambda _: [a_gradient, b_gradient],
            tolerance=2.0**-7,
        )
        return
    out = random_view(rng, floats, rows, columns) if rng.random() < 0.5 else None
    assert_refused_or_matching(
        lambda: nk.dots_packed(a, pack(), out=out),
        [a, b],
        lambda a, b: [a @ (b if transposed else b.T)],
        lambda returned: [returned if out is None else out],
    )
