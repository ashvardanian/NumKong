#!/usr/bin/env python3
"""Test the chain kernels: nk.alignment with affine gaps, nk.warping, nk.superposition and nk.warpingprocrustes_packed.

Covers: float64, float32, float16.
Baselines: NumPy dynamic programs and a known rigid motion.
Matches C++ suite: test/alignments.cpp.
Run: python -m pytest test/alignments.py

File: test/alignments.py
Author: Ash Vardanian
Date: November 30, 2026
"""

from __future__ import annotations

import math

import pytest
from base import GPU, assert_allclose, numpy_available, requires_cuda_or_rocm

import numkong as nk


if numpy_available:
    import numpy as np


def _warping_reference(costs):
    rows, columns = costs.shape
    table = np.full((rows + 1, columns + 1), math.inf)
    table[0, 0] = 0
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            table[row, column] = costs[row - 1, column - 1] + min(
                table[row - 1, column - 1], table[row, column - 1], table[row - 1, column]
            )
    return table[rows, columns]


def _alignment_reference(similarities, gap_open, gap_extend):
    rows, columns = similarities.shape
    h = np.zeros((rows + 1, columns + 1))
    e = np.full((rows + 1, columns + 1), -math.inf)
    f = np.full((rows + 1, columns + 1), -math.inf)
    best = 0.0
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            e[row, column] = max(h[row, column - 1] - gap_open, e[row, column - 1] - gap_extend)
            f[row, column] = max(h[row - 1, column] - gap_open, f[row - 1, column] - gap_extend)
            h[row, column] = max(
                h[row - 1, column - 1] + similarities[row - 1, column - 1], e[row, column], f[row, column]
            )
            if row == rows or column == columns:
                best = max(best, h[row, column])
    return best


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_warping_and_alignment_match_numpy(dtype: str, np_rng: np.random.Generator):
    for rows, columns in [(1, 1), (3, 7), (9, 4), (12, 12)]:
        costs = np_rng.random((rows, columns)).astype(dtype)
        path_rows, path_columns, cost = nk.warping(costs)
        path_rows, path_columns = np.asarray(path_rows), np.asarray(path_columns)
        assert math.isclose(cost, _warping_reference(costs.astype(np.float64)), rel_tol=1e-12)
        assert (path_rows[0], path_columns[0]) == (0, 0)
        assert (path_rows[-1], path_columns[-1]) == (rows - 1, columns - 1)
        path_costs = costs[path_rows, path_columns]
        assert math.isclose(float(path_costs.sum(dtype=np.float64)), cost, rel_tol=1e-12)
        similarities = (np_rng.random((rows, columns)) * 2 - 1).astype(dtype)
        for gap_open, gap_extend in [(0.6, 0.6), (0.6, 0.0), (0.5, 0.125)]:
            pairs_a, pairs_b, score = nk.alignment(similarities, gap_open=gap_open, gap_extend=gap_extend)
            expected = _alignment_reference(similarities.astype(np.float64), gap_open, gap_extend)
            assert math.isclose(score, expected, abs_tol=1e-12)
            assert np.asarray(pairs_a).shape == np.asarray(pairs_b).shape


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("capabilities", [None, pytest.param(GPU, marks=requires_cuda_or_rocm)], ids=["host", "gpu"])
def test_alignments_fill_out_as_the_kernels_lay_it_out(capabilities, np_rng: np.random.Generator):
    """With `out=`, the verbs fill what the kernels write, alike with and without a caller workspace."""
    rows, columns = 9, 7
    place = (lambda tensor: tensor.copy(capabilities=capabilities)) if capabilities else (lambda tensor: tensor)
    matrix = np_rng.standard_normal((rows, columns))
    record = nk.alignment_workspace(rows, columns, "float64", capabilities=capabilities)
    workspace = place(nk.zeros((record.device.fastest_bytes,), dtype="u8"))
    short = place(nk.zeros((record.device.smallest_bytes - 1,), dtype="u8"))
    for verb in (nk.alignment, nk.warping):
        dtypes = ((rows + columns,), "uint32"), ((rows + columns,), "uint32"), ((), "uint64"), ((), "float64")
        out, allocated = (tuple(place(nk.zeros(shape, dtype=dtype)) for shape, dtype in dtypes) for _ in range(2))
        assert verb(place(nk.Tensor(matrix)), out=out, workspace=workspace, capabilities=capabilities) == out
        assert verb(place(nk.Tensor(matrix)), out=allocated, capabilities=capabilities) == allocated
        with pytest.raises(ValueError, match="workspace needs at least"):
            verb(place(nk.Tensor(matrix)), out=allocated, workspace=short, capabilities=capabilities)
        if capabilities:
            nk.stream_synchronize(capabilities)
        for found, wanted in zip(allocated, out):
            np.testing.assert_array_equal(np.asarray(found), np.asarray(wanted))
        path_rows, path_columns, score = verb(matrix)
        out_rows, out_columns, out_count, out_score = map(np.asarray, out)
        count = out_count.item()
        np.testing.assert_array_equal(out_rows[:count], np.asarray(path_rows))
        np.testing.assert_array_equal(out_columns[:count], np.asarray(path_columns))
        assert out_score.item() == pytest.approx(score, rel=1e-12)
    a, b, indices = np_rng.standard_normal((6, 3)), np_rng.standard_normal((6, 3)), np.arange(6, dtype=np.uint32)
    fit = tuple(place(nk.zeros(shape, dtype="f64")) for shape in ((3, 3), (3,), ()))
    pairs = place(nk.Tensor(indices))
    assert (
        nk.superposition(place(nk.Tensor(a)), place(nk.Tensor(b)), pairs, pairs, out=fit, capabilities=capabilities)
        == fit
    )
    if capabilities:
        nk.stream_synchronize(capabilities)
    expected = nk.superposition(a, b, indices, indices)
    for found, wanted in zip(fit, expected):
        assert_allclose(np.asarray(found), np.asarray(wanted), atol=1e-9, rtol=1e-9)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_warping_propagates_nan():
    costs = np.ones((3, 3))
    costs[1, 2] = math.nan
    path_rows, path_columns, cost = nk.warping(costs)
    assert math.isnan(cost)
    assert np.asarray(path_rows).shape == np.asarray(path_columns).shape == (0,)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_superposition_recovers_a_rigid_motion(dtype: str, np_rng: np.random.Generator):
    a = np_rng.normal(size=(20, 3))
    angle = 0.9
    rotation = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    b = a @ rotation.T + np.array([1.0, -2.0, 3.0])
    pairs = np.arange(20, dtype=np.uint32)
    fitted, translation, rmsd = nk.superposition(a.astype(dtype), b.astype(dtype), pairs, pairs)
    tolerance = 1e-9 if dtype == "float64" else 1e-4
    np.testing.assert_allclose(np.asarray(fitted), rotation, atol=tolerance)
    np.testing.assert_allclose(np.asarray(translation), [1.0, -2.0, 3.0], atol=tolerance * 10)
    assert rmsd < tolerance * 10
    with pytest.raises(Exception):
        nk.superposition(a, b[:5], pairs, pairs)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
def test_warpingprocrustes_packed_vanishes_between_rigid_copies(dtype: str, np_rng: np.random.Generator):
    """A chain and its turned copy score zero and the rotation undoes the turn, while a prefix scores above zero."""
    index = np.arange(24, dtype=np.float64)
    noise = np_rng.uniform(-0.5, 0.5, size=(24, 2))
    curve = np.stack([index, 3 * np.sin(index * 0.5) + noise[:, 0], 2 * np.cos(index * 0.3) + noise[:, 1]], axis=1)
    angle = 0.9
    turn = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    chains = [curve, curve @ turn.T + [5.0, -1.0, 2.0], curve[:17], np.zeros((0, 3))]
    packs = nk.ShapesPackedMatrix(
        np.concatenate(chains), np.cumsum([0, *map(len, chains)], dtype=np.uint32), dtype=dtype
    )
    rotations = np.zeros((4, 4, 3, 3), dtype=np.float32)
    distances = np.asarray(nk.warpingprocrustes_packed(packs, packs, rotations=rotations))
    bound = {"float64": 1e-9, "float32": 1e-4, "float16": 5e-2}[dtype] * 24
    assert distances[0, 0] <= bound
    assert distances[0, 1] <= bound
    np.testing.assert_allclose(distances, distances.T, rtol=0, atol=bound)
    np.testing.assert_allclose(distances[3, 3], 0, rtol=0, atol=0)
    assert math.isinf(distances[2, 3])
    assert distances[0, 2] > 0
    np.testing.assert_allclose(rotations[0, 1, :2, :2], turn[:2, :2].T, atol=max(bound / 24, 2**-22))
