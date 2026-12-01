#!/usr/bin/env python3
"""Test the chain kernels: nk.alignment with affine gaps, nk.warping and nk.superposition.

Covers: float64, float32.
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
from base import numpy_available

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
            h[row, column] = max(h[row - 1, column - 1] + similarities[row - 1, column - 1], e[row, column], f[row, column])
            if row == rows or column == columns:
                best = max(best, h[row, column])
    return best


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_warping_and_alignment_match_numpy(dtype: str, np_rng: np.random.Generator):
    for rows, columns in [(1, 1), (3, 7), (9, 4), (12, 12)]:
        costs = np_rng.random((rows, columns)).astype(dtype)
        path, cost = nk.warping(costs)
        path = np.asarray(path)
        assert math.isclose(cost, _warping_reference(costs.astype(np.float64)), rel_tol=1e-12)
        assert tuple(path[0]) == (0, 0) and tuple(path[-1]) == (rows - 1, columns - 1)
        assert math.isclose(float(costs.astype(np.float64)[path[:, 0], path[:, 1]].sum()), cost, rel_tol=1e-12)
        similarities = (np_rng.random((rows, columns)) * 2 - 1).astype(dtype)
        for gap_open, gap_extend in [(0.6, 0.6), (0.6, 0.0), (0.5, 0.125)]:
            matches, score = nk.alignment(similarities, gap_open=gap_open, gap_extend=gap_extend)
            expected = _alignment_reference(similarities.astype(np.float64), gap_open, gap_extend)
            assert math.isclose(score, expected, abs_tol=1e-12)
            assert np.asarray(matches).shape[1] == 2


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_warping_propagates_nan():
    costs = np.ones((3, 3))
    costs[1, 2] = math.nan
    path, cost = nk.warping(costs)
    assert math.isnan(cost) and np.asarray(path).shape == (0, 2)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_superposition_recovers_a_rigid_motion(dtype: str, np_rng: np.random.Generator):
    a = np_rng.normal(size=(20, 3))
    angle = 0.9
    rotation = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    b = a @ rotation.T + np.array([1.0, -2.0, 3.0])
    path = np.stack([np.arange(20), np.arange(20)], axis=1).astype(np.uint32)
    fitted, translation, rmsd = nk.superposition(a.astype(dtype), b.astype(dtype), path)
    tolerance = 1e-9 if dtype == "float64" else 1e-4
    np.testing.assert_allclose(np.asarray(fitted), rotation, atol=tolerance)
    np.testing.assert_allclose(np.asarray(translation), [1.0, -2.0, 3.0], atol=tolerance * 10)
    assert rmsd < tolerance * 10
    with pytest.raises(Exception):
        nk.superposition(a, b[:5], path)
