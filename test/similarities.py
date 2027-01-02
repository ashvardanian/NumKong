#!/usr/bin/env python3
"""Test pairwise cross-distances: nk.cdist for all metric families.

Covers: float64, float32, float16, bfloat16, int8, uint8, sub-byte floats.
Baselines: SciPy cdist.
Matches C++ suite: test/cross_*.cpp.
Run: python -m pytest test/similarities.py

File: test/similarities.py
Author: Ash Vardanian
Date: September 9, 2024
"""

import pytest
from base import (
    NUMKONG_ATOL,
    NUMKONG_RTOL,
    PACKING_GRANULARITY,
    SETTINGS,
    assert_allclose,
    make_random,
    ml_dtypes_available,
    numpy_available,
    round_up_to,
    scipy_available,
    scipy_metric_name,
)

import numkong as nk


if numpy_available:
    import numpy as np
if scipy_available:
    import scipy.spatial.distance as spd
    from scipy.stats import entropy as scipy_entropy
if ml_dtypes_available:
    import ml_dtypes


def round_and_clip_even(values, out_dtype):
    """Rounds half to even and saturates into the integer `out_dtype`, as the kernels store integer outputs."""
    nk_dtype_conversion_info = np.iinfo(out_dtype)
    finite_values = np.nan_to_num(
        values, nan=0.0, posinf=float(nk_dtype_conversion_info.max), neginf=float(nk_dtype_conversion_info.min)
    )
    clipped_values = np.clip(finite_values, nk_dtype_conversion_info.min, nk_dtype_conversion_info.max)
    return np.rint(clipped_values).astype(out_dtype)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("ndim", SETTINGS.dims)
@pytest.mark.parametrize("metric", ["dot", "angular", "euclidean"])
def test_cdist_batches_dot_angular_and_euclidean(capabilities, ndim, dtype, metric, np_rng: np.random.Generator):
    """Verify the SIMD batch dispatch for dot, angular, and euclidean.

    Sets ``out_dtype`` equal to ``dtype`` (float64 or float32) so that the
    kernel's native output type matches and the fast packed/symmetric batch path
    is selected instead of the scalar pairwise fallback. Uses asymmetric matrix
    sizes (7 x 11) to exercise the general rectangular case.

    Dimensions are inherited from ``NUMKONG_DIMS``; capabilities from
    platform auto-detection via ``POSSIBLE_CAPABILITIES``. Baseline for ``dot``
    is ``np.dot`` (SciPy has no ``cdist`` metric for inner product); other
    metrics use ``scipy.spatial.distance.cdist``.
    """

    num_rows_a, num_rows_b = 7, 11
    a_matrix, _ = make_random((num_rows_a, ndim), dtype, np_rng)
    b_matrix, _ = make_random((num_rows_b, ndim), dtype, np_rng)

    # Use native out_dtype to force batch path (float64->float64, float32->float32)
    out_dtype = dtype
    scipy_metric = scipy_metric_name(metric)

    if metric == "dot":
        expected = np.array(
            [[np.dot(a_matrix[i], b_matrix[j]) for j in range(num_rows_b)] for i in range(num_rows_a)]
        ).astype(out_dtype)
    else:
        expected = spd.cdist(a_matrix, b_matrix, scipy_metric).astype(out_dtype)

    result = nk.cdist(a_matrix, b_matrix, metric=metric, out_dtype=out_dtype, capabilities=capabilities)
    assert_allclose(result, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("ndim", SETTINGS.dims)
@pytest.mark.parametrize("metric", ["dot", "angular", "euclidean", "sqeuclidean"])
def test_cdist_of_a_matrix_with_itself_is_symmetric(ndim, dtype, metric, np_rng: np.random.Generator):
    """Verify ``cdist(A, A)`` produces a complete, correct symmetric matrix.

    When both operands are the same object the C code takes a symmetric batch
    shortcut that only computes the upper triangle. A post-kernel mirror loop
    must fill the lower triangle. This test checks:

    1. Default ``out_dtype=float64`` (pairwise fallback on f32 input) — full
       matrix against SciPy.
    2. Native ``out_dtype=dtype`` (forces batch symmetric path) — full
       matrix, with an explicit lower-triangle mask assertion to catch missing
       mirror writes.

    No ``capability`` parameter: runs on whatever the default backend is (all
    ISA-specific paths are already covered by ``test_cdist_batches_dot_angular_and_euclidean``).
    Dimensions from ``NUMKONG_DIMS``.
    """
    a_matrix, _ = make_random((10, ndim), dtype, np_rng)

    scipy_metric = scipy_metric_name(metric)
    if metric == "dot":
        expected = np.array([[np.dot(a_matrix[i], a_matrix[j]) for j in range(10)] for i in range(10)]).astype(
            np.float64
        )
    else:
        expected = spd.cdist(a_matrix, a_matrix, scipy_metric)

    # Default out_dtype (f64) — may use pairwise fallback
    result_default = np.asarray(nk.cdist(a_matrix, a_matrix, metric=metric))
    assert_allclose(result_default, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)
    # Check lower triangle explicitly
    mask_lower = np.tril(np.ones((10, 10), dtype=bool), k=-1)
    assert_allclose(result_default[mask_lower], expected[mask_lower], atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Native out_dtype — should force batch symmetric path for f32
    native_out_dtype = dtype
    if metric == "dot":
        expected_native = np.array([[np.dot(a_matrix[i], a_matrix[j]) for j in range(10)] for i in range(10)]).astype(
            native_out_dtype
        )
    else:
        expected_native = spd.cdist(a_matrix, a_matrix, scipy_metric).astype(native_out_dtype)
    result_native = np.asarray(nk.cdist(a_matrix, a_matrix, metric=metric, out_dtype=native_out_dtype))
    assert_allclose(result_native, expected_native, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)
    assert_allclose(result_native[mask_lower], expected_native[mask_lower], atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
@pytest.mark.parametrize(
    ("ndim", "metric"),
    # Angular at ndim=1 is degenerate: single-element norms divide zero by zero
    [
        (ndim, metric)
        for metric in ("angular", "sqeuclidean", "euclidean", "dot")
        for ndim in SETTINGS.dims
        if not (metric == "angular" and ndim == 1)
    ],
)
@pytest.mark.parametrize("out_dtype", [None, "float32", "int32"])
def test_cdist_matches_scipy_for_floats(capabilities, ndim, dtype, out_dtype, metric, np_rng: np.random.Generator):
    """Broad coverage of cdist for standard IEEE float inputs.

    Exercises four metrics (angular, sqeuclidean, euclidean, dot) across three
    input dtypes (float64, float32, float16) and three output modes (default
    float64, explicit float32, explicit int32). Inputs are intentionally
    *strided* — sliced from wider arrays — so the kernel must respect non-
    contiguous memory layouts.

    Additionally tests the ``out=`` buffer path: a strided slice of a wider
    allocation is passed and checked for correct in-place writes.

    Dimensions from ``NUMKONG_DIMS``; capabilities from platform
    auto-detection. Integer output uses ``atol=1`` (discrete rounding);
    floats use ``NUMKONG_ATOL / NUMKONG_RTOL``.
    """
    num_rows_a, num_rows_b = 10, 15
    a_matrix_extended, _ = make_random((num_rows_a, ndim + 1), dtype, np_rng)
    b_matrix_extended, _ = make_random((num_rows_b, ndim + 3), dtype, np_rng)
    a_matrix = a_matrix_extended[:, :ndim]
    b_matrix = b_matrix_extended[:, :ndim]

    is_integer_output = out_dtype in ("int64", "int32", "int16", "int8", "uint64", "uint32", "uint16", "uint8")
    scipy_metric = scipy_metric_name(metric)

    if metric == "dot":
        baseline = np.array(
            [
                [np.dot(a_matrix[i].astype(np.float64), b_matrix[j].astype(np.float64)) for j in range(num_rows_b)]
                for i in range(num_rows_a)
            ]
        )
    else:
        baseline = spd.cdist(a_matrix, b_matrix, scipy_metric)

    if out_dtype is None:
        expected = baseline
        result = nk.cdist(a_matrix, b_matrix, metric, capabilities=capabilities)
    else:
        expected = round_and_clip_even(baseline, out_dtype) if is_integer_output else baseline.astype(out_dtype)
        result = nk.cdist(a_matrix, b_matrix, metric, out_dtype=out_dtype, capabilities=capabilities)

    atol = 1 if is_integer_output else NUMKONG_ATOL
    assert_allclose(result, expected, atol=atol, rtol=NUMKONG_RTOL)

    # Test out= buffer with strides
    out_np_dtype = out_dtype if out_dtype else "float64"
    output_buffer_extended = np.zeros((num_rows_a, num_rows_b + 7), dtype=out_np_dtype)
    output_buffer = output_buffer_extended[:, :num_rows_b]
    assert nk.cdist(a_matrix, b_matrix, metric, out=output_buffer, capabilities=capabilities) is None
    assert_allclose(output_buffer, expected, atol=atol, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["complex128", "complex64"])
@pytest.mark.parametrize("ndim", SETTINGS.dims)
@pytest.mark.parametrize("out_dtype", [None, "complex128", "complex64"])
@pytest.mark.parametrize("metric", ["dot", "vdot"])
def test_cdist_matches_numpy_for_complex_dots(
    capabilities, ndim, dtype, out_dtype, metric, np_rng: np.random.Generator
):
    """Verify cdist for complex-valued dot and vdot metrics.

    Tests three output modes (default complex128, explicit complex128,
    explicit complex64) for both ``dot`` (Hermitian-unaware) and ``vdot``
    (conjugate dot) metrics. Exercises:

    * 1D scalar result (single row vs single row).
    * 2D matrix result (10 x 15).
    * ``out=`` buffer path with strided column slice.

    Inputs are strided (sliced from wider allocations). Dimensions from
    ``NUMKONG_DIMS``; capabilities from platform auto-detection.
    """

    num_rows_a, num_rows_b = 10, 15
    a_matrix_extended = np_rng.standard_normal((num_rows_a, ndim + 1)).astype(dtype)
    b_matrix_extended = np_rng.standard_normal((num_rows_b, ndim + 3)).astype(dtype)
    a_matrix = a_matrix_extended[:, :ndim]
    b_matrix = b_matrix_extended[:, :ndim]
    c_matrix_extended = np_rng.standard_normal((num_rows_a, num_rows_b + 7)).astype(
        out_dtype if out_dtype else np.complex128
    )
    c_matrix = c_matrix_extended[:, :num_rows_b]

    expected = np.zeros((num_rows_a, num_rows_b), dtype=out_dtype if out_dtype else np.complex128)
    baseline_kernel = np.dot if metric == "dot" else np.vdot
    for i in range(num_rows_a):
        for j in range(num_rows_b):
            expected[i, j] = baseline_kernel(a_matrix[i], b_matrix[j])

    if out_dtype is None:
        result1d = nk.cdist(a_matrix[0], b_matrix[0], metric=metric, capabilities=capabilities)
        result2d = nk.cdist(a_matrix, b_matrix, metric=metric, capabilities=capabilities)
        assert nk.cdist(a_matrix, b_matrix, metric=metric, out=c_matrix, capabilities=capabilities) is None
    else:
        expected = expected.astype(out_dtype)
        result1d = nk.cdist(a_matrix[0], b_matrix[0], metric=metric, out_dtype=out_dtype, capabilities=capabilities)
        result2d = nk.cdist(a_matrix, b_matrix, metric=metric, out_dtype=out_dtype, capabilities=capabilities)
        assert (
            nk.cdist(a_matrix, b_matrix, metric=metric, out_dtype=out_dtype, out=c_matrix, capabilities=capabilities)
            is None
        )

    assert_allclose(result1d, expected[0, 0], atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)
    assert_allclose(result2d, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)
    assert_allclose(c_matrix, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("ndim", SETTINGS.dims)
@pytest.mark.parametrize("out_dtype", [None, "float32", "float16", "int8"])
def test_cdist_hamming_matches_scipy(capabilities, ndim, out_dtype, np_rng: np.random.Generator):
    """Verify cdist Hamming distance on packed bit vectors.

    Generates random binary matrices, packs them via ``np.packbits``, and passes
    ``dtype="uint1"`` so the kernel interprets each byte as 8 bits. Baseline is
    ``scipy.spatial.distance.cdist(bits, bits, "hamming") * ndim`` — SciPy
    normalises by dimension, so we undo that.

    Output dtype coverage: default (float64), float32, float16, int8. Integer
    output uses standard ``NUMKONG_ATOL / NUMKONG_RTOL`` (Hamming counts are exact for
    integer types but may round for float16).

    Randomised via ``@pytest.mark.repeat(SETTINGS.repetitions)``, ten times at the default
    ``NUMKONG_SCALE``. Dimensions from
    ``NUMKONG_DIMS``; capabilities from platform auto-detection.
    """

    num_rows_a, num_rows_b = 10, 15
    a_bits = np_rng.integers(2, size=(num_rows_a, ndim)).astype(np.uint8)
    b_bits = np_rng.integers(2, size=(num_rows_b, ndim)).astype(np.uint8)
    a_packed_bits, b_packed_bits = (
        np.packbits(a_bits, axis=1, bitorder="little"),
        np.packbits(b_bits, axis=1, bitorder="little"),
    )

    if out_dtype is None:
        expected = spd.cdist(a_bits, b_bits, "hamming") * ndim
        result = nk.cdist(a_packed_bits, b_packed_bits, metric="hamming", dtype="u1", capabilities=capabilities)
    else:
        raw = spd.cdist(a_bits, b_bits, "hamming") * ndim
        if np.issubdtype(np.dtype(out_dtype), np.integer):
            expected = round_and_clip_even(raw, out_dtype)
        else:
            expected = raw.astype(out_dtype)
        result = nk.cdist(
            a_packed_bits,
            b_packed_bits,
            metric="hamming",
            dtype="u1",
            out_dtype=out_dtype,
            capabilities=capabilities,
        )

    assert_allclose(result, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.repeat(SETTINGS.repetitions)
@pytest.mark.parametrize("ndim", SETTINGS.dims)
@pytest.mark.parametrize("out_dtype", [None, "float32"])
def test_cdist_jaccard_matches_scipy(capabilities, ndim, out_dtype, np_rng: np.random.Generator):
    """Verify cdist Jaccard distance on packed bit vectors.

    Same ``np.packbits`` + ``dtype="uint1"`` pattern as the Hamming test, but
    with ``metric="jaccard"``. Baseline is ``scipy.spatial.distance.cdist``
    with ``"jaccard"`` (already normalised — ratio of disagreeing bits to bits
    where at least one is set).

    Output dtype coverage: default (float64) and explicit float32.

    Randomised via ``@pytest.mark.repeat``; dimensions from
    ``NUMKONG_DIMS``; capabilities from platform auto-detection.
    """

    num_rows_a, num_rows_b = 10, 15
    a_bits = np_rng.integers(2, size=(num_rows_a, ndim)).astype(np.uint8)
    b_bits = np_rng.integers(2, size=(num_rows_b, ndim)).astype(np.uint8)
    a_packed_bits, b_packed_bits = (
        np.packbits(a_bits, axis=1, bitorder="little"),
        np.packbits(b_bits, axis=1, bitorder="little"),
    )

    if out_dtype is None:
        expected = spd.cdist(a_bits, b_bits, "jaccard")
        result = nk.cdist(a_packed_bits, b_packed_bits, metric="jaccard", dtype="u1", capabilities=capabilities)
    else:
        expected = spd.cdist(a_bits, b_bits, "jaccard").astype(out_dtype)
        result = nk.cdist(
            a_packed_bits,
            b_packed_bits,
            metric="jaccard",
            dtype="u1",
            out_dtype=out_dtype,
            capabilities=capabilities,
        )

    assert_allclose(result, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


def test_cpu_streams_refuse_a_negative_count():
    """`Stream.cpu` takes one count, where -1 is none."""
    with pytest.raises(ValueError, match="non-negative"):
        nk.Stream.cpu(-1)
    with pytest.raises(TypeError):
        nk.Stream.cpu(1, 2)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("ndim", SETTINGS.dims)
@pytest.mark.parametrize("metric", ["kullbackleibler", "jensenshannon"])
def test_cdist_divergences_match_scipy(capabilities, ndim, dtype, metric, np_rng: np.random.Generator):
    """Verify cdist for Kullback-Leibler divergence and Jensen-Shannon distance.

    Inputs are positive probability vectors (softmax of randn + epsilon) using
    asymmetric 7 x 11 matrix sizes.

    Baselines:
        * **Kullback-Leibler** — ``scipy_entropy(p, q)`` which computes
          ``sum(p * ln(p/q))`` in natural log (nats), matching ``nk.kullbackleibler``.
          Note: Kullback-Leibler is asymmetric, so ``cdist(A, B)`` != ``cdist(B, A)``.
        * **Jensen-Shannon** — ``scipy.spatial.distance.jensenshannon`` with default
          ``base=e`` (natural log), returning ``sqrt(JS divergence)`` which
          matches ``nk.jensenshannon`` directly.

    Only float64 and float32 input dtypes are supported. No ``out_dtype``
    variants — probability divergences always produce float64 output.
    Dimensions from ``NUMKONG_DIMS``; capabilities from platform
    auto-detection.
    """

    num_rows_a, num_rows_b = 7, 11
    # Positive normalized vectors (softmax of randn)
    a_raw = np.abs(np_rng.standard_normal((num_rows_a, ndim))).astype(dtype) + 1e-6
    b_raw = np.abs(np_rng.standard_normal((num_rows_b, ndim))).astype(dtype) + 1e-6
    a_matrix = (a_raw / a_raw.sum(axis=1, keepdims=True)).astype(dtype)
    b_matrix = (b_raw / b_raw.sum(axis=1, keepdims=True)).astype(dtype)

    if metric == "kullbackleibler":
        # scipy_entropy(p, q) = sum(p * ln(p/q)), natural log, matches nk.kullbackleibler
        expected = spd.cdist(
            a_matrix.astype(np.float64),
            b_matrix.astype(np.float64),
            lambda u, v: scipy_entropy(u, v),
        )
    else:
        # spd.jensenshannon defaults to base=e (natural log), returns sqrt(JS divergence)
        expected = spd.cdist(a_matrix.astype(np.float64), b_matrix.astype(np.float64), "jensenshannon")

    result = nk.cdist(a_matrix, b_matrix, metric=metric, capabilities=capabilities)
    assert_allclose(result, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    "dtype",
    ["bfloat16", "e5m2", "e4m3", "e3m2", "e2m3", "int8", "int4", "uint8", "uint4"],
)
@pytest.mark.parametrize("ndim", SETTINGS.dims)
@pytest.mark.parametrize("metric", ["dot", "euclidean"])
def test_cdist_falls_back_to_pairs_for_exotic_dtypes(ndim, dtype, metric, np_rng: np.random.Generator):
    """Verify cdist for sub-byte and non-standard types via pairwise fallback.

    Covers bfloat16, e4m3, e5m2, e2m3, e3m2, int8, uint8, int4, and uint4 for
    the ``dot`` and ``euclidean`` metrics. These dtypes have no batch-path
    kernel, so cdist always falls back to the scalar pairwise loop with float64
    output.

    Baselines are computed from the float64 arrays returned by ``make_random``
    (second return value), avoiding sub-byte row-indexing issues on
    ``nk.Tensor``. Raw numpy byte-arrays are passed to cdist with an explicit
    ``dtype=`` parameter so the C code knows how to interpret the data.

    Sub-byte types (int4, uint4, uint1) have their ``ndim`` rounded up to
    the packing alignment (2 for nibble types, 8 for bit types) so the
    kernel sees a whole number of packed bytes per row.

    No ``capability`` parameter — only the default backend is tested.
    Dimensions from ``NUMKONG_DIMS``.
    """
    ndim = round_up_to(ndim, PACKING_GRANULARITY.get(dtype, 1))

    num_rows_a, num_rows_b = 5, 7
    a_raw, a_baseline = make_random((num_rows_a, ndim), dtype, np_rng)
    b_raw, b_baseline = make_random((num_rows_b, ndim), dtype, np_rng)

    # Baseline: compute from float64 baseline arrays (avoids sub-byte row indexing issues)
    if metric == "dot":
        expected = a_baseline @ b_baseline.T
    else:
        expected = np.zeros((num_rows_a, num_rows_b), dtype=np.float64)
        for i in range(num_rows_a):
            for j in range(num_rows_b):
                expected[i, j] = np.sqrt(np.sum((a_baseline[i] - b_baseline[j]) ** 2))

    # Use raw numpy arrays with explicit dtype= for sub-byte/exotic types
    cdist_kwargs = {"metric": metric, "dtype": dtype}

    # Test with default out_dtype (f64, pairwise fallback)
    result_f64 = nk.cdist(a_raw, b_raw, **cdist_kwargs)
    assert_allclose(result_f64, expected, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize(
    ("dtype", "x", "y", "depth"),
    [
        ("uint8", 255, 254, 66052),  # one squared norm passes 2³², the other doesn't
        ("int8", -128, -127, 140000),  # the i32 dot passes 2³¹, neither norm passes 2³²
        ("int8", -128, 127, 40000),  # the distance passes 2³¹
        ("int8", -128, 127, 66052),  # the distance passes 2³² and wraps
    ],
)
def test_cdist_euclidean_of_wrapped_byte_sums(capabilities, symmetric, dtype, x, y, depth):
    """Batch distances match pair distances when the 32-bit sums behind them wrap, squared distance included."""
    a = np.stack([np.full(depth, x, dtype=dtype), np.full(depth, y, dtype=dtype)])
    b = a if symmetric else a.copy()

    distances = np.array(nk.cdist(a, b, "euclidean", out_dtype="float32", capabilities=capabilities))

    apart = float(np.sqrt(np.float32(depth * (x - y) ** 2 % 2**32)))
    assert_allclose(distances, [[0, apart], [apart, 0]], rtol=1e-5)
    assert_allclose(nk.euclidean(a[0], a[1], capabilities=capabilities), apart, rtol=1e-5)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.parametrize(
    ("rows", "columns", "depth"),
    [(1, 1, 8), (1, 5, 16), (5, 1, 16), (1, 1, 1), (2, 3, 4096), (13, 17, 97)],
)
def test_cdist_returns_every_matrix_shape(rows, columns, depth, np_rng: np.random.Generator):
    """Verify cdist output shape and correctness for diverse matrix geometries.

    Uses a hardcoded list of ``(rows, columns, depth)`` triples that exercise edge cases
    the dimension-parameterised tests miss:

    * ``(1, 1, 8)`` — minimal single-row × single-row.
    * ``(1, 5, 16)`` and ``(5, 1, 16)`` — 1-row broadcasting in each direction.
    * ``(1, 1, 1)`` — absolute minimum dimensions.
    * ``(2, 3, 4096)`` — large vector depth (exercises SIMD tail handling).
    * ``(13, 17, 97)`` — odd prime dimensions with no alignment.

    Both ``euclidean`` (may use batch path) and ``sqeuclidean`` (pairwise only)
    are tested on float32 input with default float64 output. Asserts both
    correctness (against SciPy) and output shape ``(rows, columns)``.

    Not parameterised by capability — shape handling is ISA-independent.
    """
    a_matrix, _ = make_random((rows, depth), "float32", np_rng)
    b_matrix, _ = make_random((columns, depth), "float32", np_rng)

    # euclidean (may use batch path)
    expected_euc = spd.cdist(a_matrix, b_matrix, "euclidean")
    result_euc = nk.cdist(a_matrix, b_matrix, "euclidean")
    assert result_euc.shape == (rows, columns), f"Expected shape ({rows}, {columns}), got {result_euc.shape}"
    assert_allclose(result_euc, expected_euc, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # sqeuclidean (pairwise)
    expected_sqeuc = spd.cdist(a_matrix, b_matrix, "sqeuclidean")
    result_sqeuc = nk.cdist(a_matrix, b_matrix, "sqeuclidean")
    assert result_sqeuc.shape == (rows, columns), f"Expected shape ({rows}, {columns}), got {result_sqeuc.shape}"
    assert_allclose(result_sqeuc, expected_sqeuc, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("count", [31, 64, 129])
def test_cdist_threads_match_serial(count, np_rng: np.random.Generator):
    """Verify OpenMP-parallel cdist lands within tolerance of the serial path across tile boundaries.

    Exercises both the symmetric batch path (A vs A) and the packed batch path
    (A vs B). Packed tile is 64, symmetric tile is 32, so ``count`` values are
    chosen to straddle one and two tiles.
    """
    depth = 32
    a_matrix, _ = make_random((count, depth), "float32", np_rng)
    b_matrix, _ = make_random((count, depth), "float32", np_rng)

    # Symmetric batch path
    serial_symmetric = nk.cdist(a_matrix, a_matrix, "sqeuclidean")
    parallel_symmetric = nk.cdist(a_matrix, a_matrix, "sqeuclidean", stream=nk.Stream.cpu(4))
    assert_allclose(parallel_symmetric, serial_symmetric, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Packed batch path
    serial_packed = nk.cdist(a_matrix, b_matrix, "euclidean")
    parallel_packed = nk.cdist(a_matrix, b_matrix, "euclidean", stream=nk.Stream.cpu(4))
    assert_allclose(parallel_packed, serial_packed, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("layout", ["fresh", "row_stride_0", "row_overlap", "over_input"])
@pytest.mark.parametrize("symmetric", [True, False])
def test_cdist_threads_never_change_bytes(symmetric: bool, layout: str, np_rng: np.random.Generator):
    """Metrics without a batch kernel split rows of any `out`, on one thread where its rows share bytes with others."""
    count, depth, value_bytes = 65, 520, 4
    storage = np_rng.random((2 * count, depth), dtype=np.float32)
    strides = {
        "fresh": (count * value_bytes, value_bytes),
        "row_stride_0": (0, value_bytes),
        "row_overlap": (8 * value_bytes, value_bytes),
        "over_input": (depth * value_bytes, value_bytes),
    }[layout]
    results = []
    for threads in (1, 2, 7, 64):
        inputs = storage.copy()
        a = inputs[:count]
        b = a if symmetric else inputs[count:]
        target = inputs if layout == "over_input" else np.zeros((count, count), dtype=np.float32)
        out = np.lib.stride_tricks.as_strided(target, shape=(count, count), strides=strides, writeable=True)
        assert nk.cdist(a, b, "sqeuclidean", out=out, stream=nk.Stream.cpu(threads)) is None
        results.append(target.tobytes())
    assert results.count(results[0]) == len(results)


def test_cdist_returns_scalars_and_refuses_bad_arguments(np_rng: np.random.Generator):
    """Verify cdist edge cases: scalar return, error handling, and kwarg validation.

    Covers four categories:

    1. **Scalar return** — passing two 1D vectors ``(D,)`` must return a scalar
       float, not a ``(1, 1)`` matrix.
    2. **Accepted kwargs** — a CPU ``stream=`` controls OpenMP parallelism and must
       land within tolerance of the single-threaded path.
    3. **Rejected kwargs** — unknown keywords must raise ``TypeError`` with
       "unexpected keyword" so callers get a clear error.
    4. **Input validation** — mismatched dimensions and empty matrices must
       raise ``ValueError``.

    Not parameterised — uses fixed 16-element vectors on float32.
    """
    ndim = 16
    a_vec, _ = make_random((ndim,), "float32", np_rng)
    b_vec, _ = make_random((ndim,), "float32", np_rng)

    # 1D vectors → scalar float return, not matrix
    result = nk.cdist(a_vec, b_vec, "euclidean")
    assert isinstance(result, (int, float)), f"Expected scalar for 1D inputs, got {type(result)}"

    # A CPU stream is accepted and must land within tolerance of the single-threaded result
    a_matrix = nk.ones((4, ndim), dtype="f32")
    b_matrix = nk.ones((4, ndim), dtype="f32")
    result_serial = nk.cdist(a_matrix, b_matrix, "euclidean")
    result_parallel = nk.cdist(a_matrix, b_matrix, "euclidean", stream=nk.Stream.cpu(2))
    assert_allclose(result_serial, result_parallel, atol=NUMKONG_ATOL, rtol=NUMKONG_RTOL)

    # Unknown kwargs are rejected
    with pytest.raises(TypeError, match="unexpected keyword"):
        nk.cdist(a_matrix, b_matrix, not_a_real_kwarg=2)

    # Mismatched dimensions → ValueError
    with pytest.raises(ValueError, match="Vector dimensions don't match"):
        nk.cdist(nk.ones((2, 3), dtype="f32"), nk.ones((2, 5), dtype="f32"), "euclidean")

    # Empty matrix → ValueError
    with pytest.raises(ValueError, match="Collections can't be empty"):
        nk.cdist(nk.ones((0, 3), dtype="f32"), nk.ones((2, 3), dtype="f32"), "euclidean")


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not ml_dtypes_available, reason="ml_dtypes not installed")
@pytest.mark.parametrize("ml_dtype", ["bfloat16", "float8_e4m3fn", "float8_e5m2", "float6_e2m3fn", "float6_e3m2fn"])
def test_cdist_reads_ml_dtypes_arrays(ml_dtype, np_rng: np.random.Generator):
    """Verify cdist accepts ml_dtypes arrays via __array_interface__ fallback."""
    dt = getattr(ml_dtypes, ml_dtype)
    a = np_rng.standard_normal((4, 8)).astype(np.float32).clip(-1, 1).astype(dt)
    b = np_rng.standard_normal((4, 8)).astype(np.float32).clip(-1, 1).astype(dt)
    result = nk.cdist(a, b, "dot")
    assert result.shape == (4, 4)
