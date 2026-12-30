#!/usr/bin/env python3
"""Test the many-to-many shape distances: nk.ShapesPackedMatrix and the nk.*_packed kinds.

Covers: float64, float32, float16.
Baselines: SciPy nearest-partner, assignment and linear-program references, RDKit best RMS, POT.
Matches C++ suite: test/shapes.cpp.
Run: python -m pytest test/shapes.py

File: test/shapes.py
Author: Ash Vardanian
Date: February 27, 2026
"""

from __future__ import annotations

import gc
import math
import warnings
from collections.abc import Callable

import pytest
from base import (
    GPU,
    SETTINGS,
    assert_allclose,
    collect_errors,
    numpy_available,
    pot_available,
    rdkit_available,
    requires_cuda_or_rocm,
    requires_metal,
    scipy_available,
    timed_call,
)

import numkong as nk


if numpy_available:
    import numpy as np
if scipy_available:
    from scipy.optimize import linear_sum_assignment, linprog
    from scipy.spatial.distance import cdist, directed_hausdorff
    from scipy.spatial.transform import Rotation
if rdkit_available:
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign
    from rdkit.Geometry import Point3D
if pot_available:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # POT's docstrings hold invalid escapes
        import ot

KINDS: dict[str, Callable] = {
    "hausdorffs": nk.hausdorffs_packed,
    "chamfers": nk.chamfers_packed,
    "wassersteinprocrustes": nk.wassersteinprocrustes_packed,
    "gromovwassersteins": nk.gromovwassersteins_packed,
}

FLIP_SIGNS = [tuple(-1.0 if flip >> axis & 1 else 1.0 for axis in range(3)) for flip in range(8)]
"""The axis signs of flip `s`, negating principal axis `k` when bit `k` is set."""
PROPER_FLIPS = (0, 3, 5, 6)
"""The flips that are rotations, the rest being reflections."""
INPUT_TOLERANCES = {"float64": 1e-5, "float32": 1e-5, "float16": 3e-2}
"""The absolute error of values that also see points rounded to the pack dtype, the inputs worst seen at 1e-6
and 1.6e-2, or the unpacked points that `packed_coordinates` poses back."""
DISTANCE_DTYPES = {"float64": np.float64, "float32": np.float64, "float16": np.float32} if numpy_available else {}


def random_cloud(generator: np.random.Generator, points: int) -> np.ndarray:
    """An anisotropic Gaussian cloud, so its principal axes are well separated."""
    return generator.standard_normal((points, 3)) * np.array([3.0, 2.0, 1.0])


def concatenated(*clouds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The clouds back to back and the first row of each, then their total, as `nk.ShapesPackedMatrix` takes them."""
    return np.concatenate(clouds), np.cumsum([0, *map(len, clouds)], dtype=np.uint32)


def random_rotation(generator: np.random.Generator) -> np.ndarray:
    """A uniformly random proper rotation."""
    orthogonal, triangular = np.linalg.qr(generator.standard_normal((3, 3)))
    orthogonal *= np.sign(np.diag(triangular))
    if np.linalg.det(orthogonal) < 0:
        orthogonal[:, 0] *= -1
    return orthogonal


def packed_coordinates(packed: nk.ShapesPackedMatrix) -> list[np.ndarray]:
    """The packed points of every cloud in float64, posed back from its unpacked points x as x′ = Q (x − c) / scale."""
    poses = zip(*(np.asarray(array, dtype=np.float64) for array in (packed.frames, packed.centroids, packed.scales)))
    clouds = []
    for index, (frame, centroid, scale) in enumerate(poses):
        points = np.asarray(packed.unpack(index), dtype=np.float64)
        clouds.append((points - centroid) @ Rotation.from_quat(frame).as_matrix().T / scale)
    return clouds


def rotations_buffer(a_packed: nk.ShapesPackedMatrix, b_packed: nk.ShapesPackedMatrix) -> np.ndarray:
    """A NaN-filled `rotations=` output for every pair of `a_packed` and `b_packed`."""
    return np.full((len(a_packed), len(b_packed), 3, 3), np.nan, dtype=np.float32)


def reference_chamfer(a: np.ndarray, b: np.ndarray) -> float:
    """½ × (meanᵢ minⱼ ‖aᵢ − S·bⱼ‖ + meanⱼ minᵢ ‖aᵢ − S·bⱼ‖), the best of the 8 flips S."""
    if len(a) == 0 or len(b) == 0:
        return 0.0 if len(a) == len(b) else math.inf
    best = math.inf
    for signs in FLIP_SIGNS:
        distances = cdist(a, b * signs)
        best = min(best, 0.5 * (distances.min(axis=1).mean() + distances.min(axis=0).mean()))
    return best


def reference_hausdorff(a: np.ndarray, b: np.ndarray) -> float:
    """max(maxᵢ minⱼ ‖aᵢ − S·bⱼ‖, maxⱼ minᵢ ‖aᵢ − S·bⱼ‖), the best of the 8 flips S."""
    if len(a) == 0 or len(b) == 0:
        return 0.0 if len(a) == len(b) else math.inf
    best = math.inf
    for signs in FLIP_SIGNS:
        (forward, *_), (backward, *_) = directed_hausdorff(a, b * signs), directed_hausdorff(b * signs, a)
        best = min(best, max(forward, backward))
    return best


def assignment_plan(costs: np.ndarray) -> np.ndarray:
    """The optimal transport plan between equal uniform weights, a scaled permutation."""
    rows, columns = linear_sum_assignment(costs)
    plan = np.zeros_like(costs)
    plan[rows, columns] = 1.0 / len(costs)
    return plan


def linprog_plan(costs: np.ndarray) -> np.ndarray:
    """The optimal transport plan between uniform weights of any sizes, a vertex of its polytope."""
    rows, columns = costs.shape
    marginals = np.vstack([np.kron(np.eye(rows), np.ones(columns)), np.kron(np.ones(rows), np.eye(columns))])
    weights = np.concatenate([np.full(rows, 1.0 / rows), np.full(columns, 1.0 / columns)])
    solution = linprog(costs.ravel(), A_eq=marginals, b_eq=weights, bounds=(0, None), method="highs-ds")
    assert solution.success, solution.message
    return solution.x.reshape(rows, columns)


def kabsch_rotation(plan: np.ndarray, a: np.ndarray, b: np.ndarray, signs: tuple[float, ...]) -> np.ndarray:
    """The rotation best superposing `b` onto `a` under `plan`, a reflection when the start `signs` is one."""
    left, _, right_transposed = np.linalg.svd(b.T @ plan.T @ a)
    right = right_transposed.T
    if np.linalg.det(right @ left.T) * math.prod(signs) < 0:
        right[:, 2] *= -1
    return right @ left.T


def alternate_from_flips(
    a: np.ndarray, b: np.ndarray, transport: Callable[[np.ndarray], np.ndarray]
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Alternates `transport` with Kabsch from each of the 8 flips while the squared cost falls,
    returning every start's best squared cost, plan and rotation."""
    starts = []
    for signs in FLIP_SIGNS:
        rotation, best, best_plan, best_rotation = np.diag(signs), math.inf, None, None
        while True:
            costs = cdist(a, b @ rotation.T, "sqeuclidean")
            plan = transport(costs)
            value = float(np.sum(plan * costs))
            if not value < best:
                break
            best, best_plan, best_rotation = value, plan, rotation
            rotation = kabsch_rotation(plan, a, b, signs)
        starts.append((best, best_plan, best_rotation))
    return starts


def reference_wassersteinprocrustes(a: np.ndarray, b: np.ndarray, transport: Callable) -> float:
    """√ of the best squared transport cost over the 8 alternations."""
    return math.sqrt(min(cost for cost, _, _ in alternate_from_flips(a, b, transport)))


def reference_gromovwasserstein(a: np.ndarray, b: np.ndarray) -> float:
    """½ · √ of the best square loss that 32 Frank-Wolfe steps with exact linear steps reach from the
    best proper and the best mirrored Wasserstein-Procrustes plans and the product plan."""
    rows, columns = len(a), len(b)
    starts = alternate_from_flips(a, b, linprog_plan)
    proper = min((starts[flip] for flip in PROPER_FLIPS), key=lambda start: start[0])
    mirrored = min((starts[flip] for flip in range(8) if flip not in PROPER_FLIPS), key=lambda start: start[0])
    distances_a, distances_b = cdist(a, a), cdist(b, b)
    constant = np.sum(distances_a**2) / rows**2 + np.sum(distances_b**2) / columns**2
    best = math.inf
    for plan in (proper[1], mirrored[1], np.full((rows, columns), 1.0 / (rows * columns))):
        gradient = distances_a @ plan @ distances_b
        product = np.sum(gradient * plan)
        for _ in range(32):
            vertex = linprog_plan(-gradient)
            vertex_gradient = distances_a @ vertex @ distances_b
            cross = np.sum(gradient * vertex)
            linear, quadratic = cross - product, np.sum(vertex_gradient * vertex) - 2 * cross + product
            curvature, slope = -2 * quadratic, -4 * linear
            if curvature > 0:
                step = min(max(-slope / (2 * curvature), 0.0), 1.0)
            else:
                step = 1.0 if curvature + slope < 0 else 0.0
            if step == 0:
                break
            plan = (1 - step) * plan + step * vertex
            gradient = (1 - step) * gradient + step * vertex_gradient
            product = np.sum(gradient * plan)
        best = min(best, constant - 2 * product)
    return 0.5 * math.sqrt(max(best, 0.0))


def check_against_reference(stats, capabilities, kind: str, dtype: str, a_packed, b_packed, reference) -> None:
    """Scores every cloud pair with `kind` and compares each distance to `reference` on the posed-back packed points."""
    result_ns, distances = timed_call(KINDS[kind], a_packed, b_packed, capabilities=capabilities)
    distances = np.asarray(distances)
    assert distances.dtype == DISTANCE_DTYPES[dtype]
    a_clouds, b_clouds = packed_coordinates(a_packed), packed_coordinates(b_packed)
    accurate_ns, expected = timed_call(lambda: np.array([[reference(a, b) for b in b_clouds] for a in a_clouds]))
    assert_allclose(distances, expected, atol=INPUT_TOLERANCES[dtype], rtol=0, err_msg=kind)
    points = max(len(a_packed.unpack(index)) for index in range(len(a_packed)))
    capability = capabilities.name.lower().replace("|", "+")
    collect_errors(
        kind, points, dtype, expected, accurate_ns, None, 0, distances, result_ns, stats, capability=capability
    )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.repeat(SETTINGS.reduced_repetitions)
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
def test_chamfers_and_hausdorffs_match_brute_force(stats, capabilities, dtype: str, np_rng: np.random.Generator):
    """Chamfer and Hausdorff against brute-force `cdist` and `directed_hausdorff` over the 8 flips."""
    sizes = [SETTINGS.shape_points, SETTINGS.shape_points // 3 + 1, 17]
    a_packed = nk.ShapesPackedMatrix(*concatenated(*[random_cloud(np_rng, size) for size in sizes]), dtype=dtype)
    b_packed = nk.ShapesPackedMatrix(*concatenated(*[random_cloud(np_rng, size) for size in sizes[1:]]), dtype=dtype)
    check_against_reference(stats, capabilities, "chamfers", dtype, a_packed, b_packed, reference_chamfer)
    check_against_reference(stats, capabilities, "hausdorffs", dtype, a_packed, b_packed, reference_hausdorff)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.repeat(SETTINGS.reduced_repetitions)
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
def test_wassersteinprocrustes_matches_assignments_on_equal_sizes(
    stats, capabilities, dtype: str, np_rng: np.random.Generator
):
    """Wasserstein-Procrustes against assignments alternated with Kabsch from the same 8 flip starts."""
    a_packed = nk.ShapesPackedMatrix(*concatenated(*[random_cloud(np_rng, 16) for _ in range(2)]), dtype=dtype)
    b_packed = nk.ShapesPackedMatrix(*concatenated(*[random_cloud(np_rng, 16) for _ in range(3)]), dtype=dtype)
    check_against_reference(
        stats,
        capabilities,
        "wassersteinprocrustes",
        dtype,
        a_packed,
        b_packed,
        lambda a, b: reference_wassersteinprocrustes(a, b, assignment_plan),
    )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.repeat(SETTINGS.reduced_repetitions)
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
def test_wassersteinprocrustes_matches_transport_on_unequal_sizes(
    stats, capabilities, dtype: str, np_rng: np.random.Generator
):
    """Wasserstein-Procrustes against `linprog` transport alternated with Kabsch from the 8 flip starts."""
    a_packed = nk.ShapesPackedMatrix(*concatenated(*[random_cloud(np_rng, points) for points in (7, 12)]), dtype=dtype)
    b_packed = nk.ShapesPackedMatrix(*concatenated(*[random_cloud(np_rng, points) for points in (11, 5)]), dtype=dtype)
    check_against_reference(
        stats,
        capabilities,
        "wassersteinprocrustes",
        dtype,
        a_packed,
        b_packed,
        lambda a, b: reference_wassersteinprocrustes(a, b, linprog_plan),
    )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.repeat(SETTINGS.reduced_repetitions)
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
def test_gromovwassersteins_match_frank_wolfe(stats, capabilities, dtype: str, np_rng: np.random.Generator):
    """Gromov-Wasserstein against Frank-Wolfe with `linprog` linear steps from the same three starts."""
    a_packed = nk.ShapesPackedMatrix(*concatenated(*[random_cloud(np_rng, points) for points in (6, 9)]), dtype=dtype)
    b_packed = nk.ShapesPackedMatrix(*concatenated(*[random_cloud(np_rng, points) for points in (8, 6)]), dtype=dtype)
    check_against_reference(
        stats, capabilities, "gromovwassersteins", dtype, a_packed, b_packed, reference_gromovwasserstein
    )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
def test_wassersteinprocrustes_equals_kabsch(capabilities, np_rng: np.random.Generator):
    """When the known correspondence is the optimal plan, Wasserstein-Procrustes is the Kabsch RMSD and
    returns its rotation."""
    a = random_cloud(np_rng, 32)
    # Noise far below the spacing between points keeps the correspondence the optimal plan
    b = (a + np_rng.normal(scale=0.01, size=a.shape)) @ random_rotation(np_rng) + np_rng.normal(size=3)
    a_packed, b_packed = (
        nk.ShapesPackedMatrix(*concatenated(a), dtype="f32"),
        nk.ShapesPackedMatrix(*concatenated(b), dtype="f32"),
    )
    rotations = rotations_buffer(a_packed, b_packed)
    distances = nk.wassersteinprocrustes_packed(a_packed, b_packed, rotations=rotations, capabilities=capabilities)
    rotation, root_sum_squares = Rotation.align_vectors(a - a.mean(axis=0), b - b.mean(axis=0))
    assert_allclose(float(distances[0, 0]), root_sum_squares / math.sqrt(len(a)), atol=0, rtol=2e-5)
    assert_allclose(rotations[0, 0], rotation.as_matrix(), atol=1e-6, rtol=0)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not rdkit_available, reason="RDKit is not installed")
def test_wassersteinprocrustes_stays_below_rdkit_best_rms(capabilities, np_rng: np.random.Generator):
    """No atom mapping RDKit's symmetry-aware best RMS tries beats the optimal transport plan."""
    molecule = Chem.AddHs(Chem.MolFromSmiles("CC(=O)Nc1ccc(O)cc1"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=42) == 0
    reference = molecule.GetConformer().GetPositions()
    perturbed = reference @ random_rotation(np_rng) + np_rng.normal(size=3)
    perturbed += np_rng.normal(scale=0.05, size=perturbed.shape)
    probe = Chem.Mol(molecule)
    for atom, point in enumerate(perturbed):
        probe.GetConformer().SetAtomPosition(atom, Point3D(*point))
    best_rms = rdMolAlign.GetBestRMS(probe, molecule)
    distances = nk.wassersteinprocrustes_packed(
        nk.ShapesPackedMatrix(*concatenated(reference), dtype="f32"),
        nk.ShapesPackedMatrix(*concatenated(perturbed), dtype="f32"),
        capabilities=capabilities,
    )
    assert float(distances[0, 0]) <= best_rms + 1e-6


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.skipif(not pot_available, reason="POT is not installed")
def test_gromovwassersteins_end_no_worse_than_pot(capabilities, np_rng: np.random.Generator):
    """On shuffled noisy copies, the Wasserstein-Procrustes starts end no worse than POT's product start."""
    a = random_cloud(np_rng, 12)
    b = (a + np_rng.normal(scale=0.02, size=a.shape))[np_rng.permutation(12)] @ random_rotation(np_rng)
    distances = nk.gromovwassersteins_packed(
        nk.ShapesPackedMatrix(*concatenated(a), dtype="f32"),
        nk.ShapesPackedMatrix(*concatenated(b), dtype="f32"),
        capabilities=capabilities,
    )
    weights = np.full(12, 1.0 / 12)
    loss = ot.gromov.gromov_wasserstein2(cdist(a, a), cdist(b, b), weights, weights, loss_fun="square_loss")
    assert float(distances[0, 0]) <= 0.5 * math.sqrt(max(loss, 0.0)) + 1e-6


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
@pytest.mark.parametrize("kind", list(KINDS))
def test_swapped_sides_transpose(capabilities, kind: str, dtype: str, np_rng: np.random.Generator):
    """Swapping the sides transposes the distances and the rotations with them, within tolerance."""
    a_packed = nk.ShapesPackedMatrix(
        *concatenated(*[random_cloud(np_rng, points) for points in (5, 9, 0)]), dtype=dtype
    )
    b_packed = nk.ShapesPackedMatrix(
        *concatenated(*[random_cloud(np_rng, points) for points in (8, 0, 6, 9)]), dtype=dtype
    )
    forward_rotations, backward_rotations = rotations_buffer(a_packed, b_packed), rotations_buffer(b_packed, a_packed)
    forward = KINDS[kind](a_packed, b_packed, rotations=forward_rotations, capabilities=capabilities)
    backward = KINDS[kind](b_packed, a_packed, rotations=backward_rotations, capabilities=capabilities)
    assert_allclose(np.asarray(forward), np.asarray(backward).T)
    assert_allclose(forward_rotations, backward_rotations.transpose(1, 0, 3, 2))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("threads", [0, 4])
def test_shapes_threads_match_serial(capabilities, kind: str, threads: int, np_rng: np.random.Generator):
    """Packing and scoring on several threads lands within tolerance of the serial poses, distances and rotations."""
    a_clouds = [random_cloud(np_rng, points) for points in (5, 9, 0, 7, 3)]
    b_clouds = [random_cloud(np_rng, points) for points in (8, 0, 6)]
    serial_a, serial_b = (
        nk.ShapesPackedMatrix(*concatenated(*a_clouds)),
        nk.ShapesPackedMatrix(*concatenated(*b_clouds)),
    )
    parallel_a, parallel_b = (
        nk.ShapesPackedMatrix(*concatenated(*a_clouds), stream=nk.Stream.cpu(threads)),
        nk.ShapesPackedMatrix(*concatenated(*b_clouds), stream=nk.Stream.cpu(threads)),
    )
    assert_allclose(np.asarray(parallel_a.frames), np.asarray(serial_a.frames))
    serial_rotations, parallel_rotations = rotations_buffer(serial_a, serial_b), rotations_buffer(serial_a, serial_b)
    serial = KINDS[kind](serial_a, serial_b, rotations=serial_rotations, capabilities=capabilities)
    parallel = KINDS[kind](
        parallel_a, parallel_b, rotations=parallel_rotations, stream=nk.Stream.cpu(threads), capabilities=capabilities
    )
    assert_allclose(np.asarray(parallel), np.asarray(serial))
    assert_allclose(parallel_rotations, serial_rotations)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
@pytest.mark.parametrize("kind", list(KINDS))
def test_rigid_motions_preserve_distances(kind: str, dtype: str, np_rng: np.random.Generator):
    """Rotating, mirroring and moving either cloud before packing leaves every distance unchanged."""
    clouds = [random_cloud(np_rng, points) for points in (10, 7)]
    mirror = np.diag([1.0, -1.0, 1.0])
    moved = [cloud @ random_rotation(np_rng) @ mirror + np_rng.normal(scale=5.0, size=3) for cloud in clouds]
    original = KINDS[kind](
        nk.ShapesPackedMatrix(*concatenated(*clouds), dtype=dtype),
        nk.ShapesPackedMatrix(*concatenated(*clouds[::-1]), dtype=dtype),
    )
    rigid = KINDS[kind](
        nk.ShapesPackedMatrix(*concatenated(*moved), dtype=dtype),
        nk.ShapesPackedMatrix(*concatenated(*moved[::-1]), dtype=dtype),
    )
    assert_allclose(np.asarray(rigid), np.asarray(original), atol=INPUT_TOLERANCES[dtype], rtol=0)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
@pytest.mark.parametrize("kind", list(KINDS))
def test_rotations_superpose_rigid_copies(capabilities, kind: str, dtype: str, np_rng: np.random.Generator):
    """Between a cloud and its shuffled rigid motion, every kind vanishes and its rotation maps b onto a."""
    a = random_cloud(np_rng, 11)
    order = np_rng.permutation(11)
    b = a[order] @ random_rotation(np_rng) + np_rng.normal(scale=3.0, size=3)
    a_packed, b_packed = (
        nk.ShapesPackedMatrix(*concatenated(a), dtype=dtype),
        nk.ShapesPackedMatrix(*concatenated(b), dtype=dtype),
    )
    rotations = rotations_buffer(a_packed, b_packed)
    distances = KINDS[kind](a_packed, b_packed, rotations=rotations, capabilities=capabilities)
    assert_allclose(float(distances[0, 0]), 0.0, atol=INPUT_TOLERANCES[dtype], rtol=0)
    (a_centroid,), (b_centroid,) = np.asarray(a_packed.centroids), np.asarray(b_packed.centroids)
    superposed = (b - b_centroid) @ rotations[0, 0].T.astype(np.float64) + a_centroid
    assert_allclose(superposed, a[order], atol=INPUT_TOLERANCES[dtype], rtol=0)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
def test_normalized_packs_ignore_size(capabilities, dtype: str, np_rng: np.random.Generator):
    """Normalized packs keep each RMS radius as the scale, and every kind scores a cloud about zero against
    its turned, moved and 3.7× grown copy between them, but not between plain packs."""
    a = random_cloud(np_rng, 11)
    b = 3.7 * a @ random_rotation(np_rng) + np_rng.normal(scale=3.0, size=3)
    tolerance = INPUT_TOLERANCES[dtype]
    scales = np.asarray(nk.ShapesPackedMatrix.normalized(*concatenated(a, b), dtype=dtype).scales)
    radii = [math.sqrt(np.mean(np.sum((cloud - cloud.mean(axis=0)) ** 2, axis=1))) for cloud in (a, b)]
    assert scales.dtype == DISTANCE_DTYPES[dtype]
    assert_allclose(scales, radii, atol=0, rtol=tolerance)
    normalized = (
        nk.ShapesPackedMatrix.normalized(*concatenated(a), dtype=dtype),
        nk.ShapesPackedMatrix.normalized(*concatenated(b), dtype=dtype),
    )
    plain = nk.ShapesPackedMatrix(*concatenated(a), dtype=dtype), nk.ShapesPackedMatrix(*concatenated(b), dtype=dtype)
    for kind, kernel in KINDS.items():
        scaled_away = kernel(*normalized, capabilities=capabilities)
        scaled_apart = kernel(*plain, capabilities=capabilities)
        assert float(scaled_away[0, 0]) <= tolerance, kind
        assert float(scaled_apart[0, 0]) > tolerance * scales[1], kind


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("kind", list(KINDS))
def test_empty_clouds_are_zero_or_infinitely_apart(capabilities, kind: str, np_rng: np.random.Generator):
    """Two empty clouds are 0 apart, an empty and a non-empty one infinitely, with identity rotations."""
    packed = nk.ShapesPackedMatrix(*concatenated(np.zeros((0, 3)), random_cloud(np_rng, 4)))
    rotations = rotations_buffer(packed, packed)
    distances = np.asarray(KINDS[kind](packed, packed, rotations=rotations, capabilities=capabilities))
    assert_allclose(distances[0, 0], 0.0, atol=0, rtol=0)
    assert math.isinf(distances[0, 1])
    assert math.isinf(distances[1, 0])
    for row, column in ((0, 0), (0, 1), (1, 0)):
        assert_allclose(rotations[row, column], np.eye(3, dtype=np.float32), atol=0, rtol=0)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
def test_packed_poses_are_the_input_moments(dtype: str, np_rng: np.random.Generator):
    """The centroids are the input means, the frames unit quaternions, and the spreads and radii the moments
    and norms of the packed points, the spreads also within a relative tolerance as squared lengths."""
    clouds = [random_cloud(np_rng, points) + np_rng.normal(scale=4.0, size=3) for points in (13, 1, 40)]
    packed = nk.ShapesPackedMatrix(*concatenated(*clouds), dtype=dtype)
    assert [len(packed.unpack(index)) for index in range(3)] == [13, 1, 40]
    field_dtype = DISTANCE_DTYPES[dtype]
    centroids, frames, spreads, max_radii = (
        np.asarray(array) for array in (packed.centroids, packed.frames, packed.spreads, packed.max_radii)
    )
    assert (centroids.shape, frames.shape, spreads.shape, max_radii.shape) == ((3, 3), (3, 4), (3, 3), (3,))
    assert centroids.dtype == frames.dtype == spreads.dtype == max_radii.dtype == field_dtype
    tolerance = INPUT_TOLERANCES[dtype]
    for cloud, coordinates, centroid, frame, spread, max_radius in zip(
        clouds, packed_coordinates(packed), centroids, frames, spreads, max_radii
    ):
        assert_allclose(centroid, cloud.mean(axis=0), atol=tolerance, rtol=0)
        assert_allclose(np.linalg.norm(frame), 1.0, atol=1e-12 if dtype == "float32" else 1e-6, rtol=0)
        moments = np.flip(np.linalg.eigvalsh(coordinates.T @ coordinates / len(coordinates)))
        assert_allclose(spread, moments, atol=tolerance, rtol=tolerance)
        assert np.all(np.diff(spread) <= 0)
        assert_allclose(max_radius, np.linalg.norm(coordinates, axis=1).max(), atol=tolerance, rtol=0)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
def test_unpack_round_trips(dtype: str, np_rng: np.random.Generator):
    """Unpacking returns every input point in the pack dtype within storage rounding, and normalized packs
    return them at their original scale."""
    clouds = [random_cloud(np_rng, points) + np_rng.normal(scale=4.0, size=3) for points in (13, 1, 0)]
    for pack in (nk.ShapesPackedMatrix, nk.ShapesPackedMatrix.normalized):
        packed = pack(*concatenated(*clouds), dtype=dtype)
        for index, cloud in enumerate(clouds[:2]):
            unpacked = np.asarray(packed.unpack(index))
            assert unpacked.dtype == np.dtype(dtype)
            assert_allclose(unpacked, cloud, atol=INPUT_TOLERANCES[dtype], rtol=0)
        assert packed.unpack(-1).shape == (0, 3)
        with pytest.raises(IndexError):
            packed.unpack(3)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_shapes_packs_pick_their_dtype(np_rng: np.random.Generator):
    """float16 input packs as float16, anything else as float32, unless `dtype` says otherwise."""
    cloud = random_cloud(np_rng, 6)
    assert nk.ShapesPackedMatrix(*concatenated(cloud)).dtype == "float32"
    assert nk.ShapesPackedMatrix(*concatenated(cloud.astype(np.float16))).dtype == "float16"
    assert nk.ShapesPackedMatrix(*concatenated(cloud.astype(np.float32)), dtype="f16").dtype == "float16"
    assert nk.ShapesPackedMatrix(*concatenated(cloud.astype(np.float16), cloud), dtype="f32").dtype == "float32"
    spaced = np.repeat(cloud, 2, axis=0)
    strided = spaced[::2]
    strided_packed, contiguous_packed = (
        nk.ShapesPackedMatrix(strided, np.array([0, 6], dtype=np.uint32)),
        nk.ShapesPackedMatrix(*concatenated(cloud)),
    )
    assert_allclose(np.asarray(strided_packed.unpack(0)), np.asarray(contiguous_packed.unpack(0)))
    for dtype, distance_dtype in DISTANCE_DTYPES.items():
        packed = nk.ShapesPackedMatrix(*concatenated(cloud), dtype=dtype)
        distances = np.asarray(nk.chamfers_packed(packed, packed))
        assert distances.dtype == distance_dtype
        assert distances.shape == (1, 1)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_packed_row_ranges_score_their_rows(np_rng: np.random.Generator):
    """`rows_begin` and `rows_end` score only their rows, as the whole call does, into one `out=`."""
    clouds = [random_cloud(np_rng, points) for points in (3, 5, 8, 13, 21)]
    packed = nk.ShapesPackedMatrix(*concatenated(*clouds))
    assert len(packed) == packed.clouds == 5
    assert packed.shape == (5, packed.points) == (5, 50)
    expected = np.asarray(nk.chamfers_packed(packed, packed))
    ranged = np.asarray(nk.chamfers_packed(packed, packed, rows_begin=1, rows_end=3))
    assert_allclose(ranged[1:3], expected[1:3])
    assert not ranged[[0, 3, 4]].any()
    out = np.full((5, 5), -1.0)
    for rows_begin, rows_end in ((3, 5), (0, 3)):
        nk.chamfers_packed(packed, packed, rows_begin=rows_begin, rows_end=rows_end, out=out)
    assert_allclose(out, expected)
    with pytest.raises(IndexError):
        nk.chamfers_packed(packed, packed, rows_begin=2, rows_end=6)
    with pytest.raises(IndexError):
        nk.chamfers_packed(packed, packed, rows_begin=3, rows_end=2)
    with pytest.raises(IndexError):
        packed.unpack(5)
    with pytest.raises(TypeError):
        packed[0]


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("kind", list(KINDS))
def test_copy_keeps_the_distances(kind: str, np_rng: np.random.Generator):
    """`copy` moves the packs into unified memory that outlives its source, and it scores as it did."""
    packed = nk.ShapesPackedMatrix(*concatenated(*[random_cloud(np_rng, points) for points in (3, 8, 21)]))
    expected = np.asarray(KINDS[kind](packed, packed))
    copied = packed.copy(capabilities=nk.capabilities_enabled_cpu)
    del packed
    gc.collect()
    assert_allclose(np.asarray(KINDS[kind](copied, copied)), expected)
    from_second_row = np.asarray(KINDS[kind](copied, copied, rows_begin=1))
    assert_allclose(from_second_row[1:], expected[1:])


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_copy_refuses_what_it_cannot_place(np_rng: np.random.Generator):
    """`copy` names one group of capabilities, and a group without a device has no unified memory."""
    packed = nk.ShapesPackedMatrix(*concatenated(random_cloud(np_rng, 4)))
    missing = 1 << 59  # CDNA5, never compiled here
    with pytest.raises(RuntimeError):
        packed.copy(capabilities=missing)
    with pytest.raises(TypeError):
        packed.copy()
    with pytest.raises(TypeError):
        packed.copy(nk.capabilities_enabled_cpu, capabilities=nk.capabilities_enabled_cpu)
    with pytest.raises(TypeError):
        packed.copy(nk.capabilities_enabled_cpu, 0)
    with pytest.raises(TypeError):
        packed.copy(capabilities="gpu")


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_unified_tensors_stay_fixed():
    """`copy(capabilities=)` keeps the values, its views keep the block alive, and its storage never moves."""
    source = nk.zeros((2, 3), dtype="f32")
    np.asarray(source).fill(7.0)
    unified = source.copy(capabilities=nk.capabilities_enabled_cpu)
    view = unified[1]
    del source, unified
    gc.collect()
    np.testing.assert_array_equal(np.asarray(view), np.full(3, 7.0, dtype=np.float32))

    unified = nk.zeros((2, 3), dtype="f32").copy(capabilities=nk.capabilities_enabled_cpu)
    with pytest.raises(BufferError):
        unified.resize(3, 2)
    with pytest.raises(BufferError):
        unified.reserve(64)
    with pytest.raises(TypeError):
        unified.copy(out=nk.zeros((2, 3), dtype="f32"), capabilities=nk.capabilities_enabled_cpu)
    with pytest.raises(RuntimeError):
        unified.copy(capabilities=1 << 59)
    assert unified.copy().reserve(64) is None


METAL_TOLERANCES = {
    "rmsds": 5e-3,
    "hausdorffs": 1e-3,
    "chamfers": 1e-3,
    "wassersteinprocrustes": 1e-2,
    "gromovwassersteins": 2e-2,
}
"""The widest gap to the serial kernels; RMSD's root turns float32 rounding near zero into about 2e-3."""


def metal_operands(generator: np.random.Generator, kind: str, stream: nk.Stream | None = None):
    """Unified float16 packs of `kind`'s clouds on Metal, their heap source, and a Metal output of `[3,3]`."""
    gpu = nk.capabilities_enabled_metal(0)
    points = (11, 11, 11) if kind == "rmsds" else (6, 11, 17)
    clouds = [random_cloud(generator, count).astype(np.float16) for count in points]
    heap = nk.ShapesPackedMatrix(*concatenated(*clouds), dtype="f16")
    distances = nk.zeros((3, 3), dtype="f32").copy(capabilities=gpu, stream=stream)
    return gpu, heap, heap.copy(gpu, stream=stream), distances


def metal_call_arguments(kind: str, packs: nk.ShapesPackedMatrix, gpu, stream: nk.Stream | None = None) -> dict:
    """The `workspace=` a Metal transport kind needs, in unified memory, or nothing."""
    sizes = {
        "wassersteinprocrustes": nk.wassersteinprocrustes_packed_workspace,
        "gromovwassersteins": nk.gromovwassersteins_packed_workspace,
    }
    if kind not in sizes:
        return {}
    bytes_needed = sizes[kind](packs, packs, capabilities=gpu).device.fastest_bytes
    return {"workspace": nk.zeros(bytes_needed, dtype="u8").copy(capabilities=gpu, stream=stream)}


METAL_KINDS = {"rmsds": nk.rmsds_packed, **KINDS}


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_metal
@pytest.mark.parametrize("kind", list(METAL_KINDS))
def test_metal_matches_serial(kind: str, np_rng: np.random.Generator):
    """Every kind on Metal lands within tolerance of the serial kernels."""
    gpu, heap, packs, out = metal_operands(np_rng, kind)
    expected = np.asarray(METAL_KINDS[kind](heap, heap, capabilities=nk.Capability.SERIAL))
    result = METAL_KINDS[kind](packs, packs, out=out, capabilities=gpu, **metal_call_arguments(kind, packs, gpu))
    assert result is out
    nk.stream_synchronize(gpu)
    assert_allclose(np.asarray(out), expected, atol=METAL_TOLERANCES[kind])


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_metal
@pytest.mark.parametrize("kind", ["hausdorffs", "chamfers"])
def test_metal_keeps_distances_within_the_limit(kind: str, np_rng: np.random.Generator):
    """Under `limit=` Metal stays exact below it and reports a lower bound past it."""
    gpu, heap, packs, out = metal_operands(np_rng, kind)
    exact = np.asarray(KINDS[kind](heap, heap, capabilities=nk.Capability.SERIAL))
    limit = float(np.median(exact))
    KINDS[kind](packs, packs, out=out, limit=limit, capabilities=gpu)
    nk.stream_synchronize(gpu)
    found = np.asarray(out)
    within = exact <= limit
    assert_allclose(found[within], exact[within], atol=METAL_TOLERANCES[kind])
    assert np.all(found[~within] > limit - METAL_TOLERANCES[kind])
    assert np.all(found[~within] <= exact[~within] + METAL_TOLERANCES[kind])


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_metal
@pytest.mark.parametrize("kind", list(KINDS))
def test_metal_rotations_superpose(kind: str, np_rng: np.random.Generator):
    """The rotations of a Metal call take a rigid copy back onto its cloud."""
    gpu = nk.capabilities_enabled_metal(0)
    cloud = random_cloud(np_rng, 12).astype(np.float16)
    rotation = random_rotation(np_rng)
    moved = (cloud.astype(np.float64) @ rotation.T).astype(np.float16)
    a, b = (
        nk.ShapesPackedMatrix(*concatenated(cloud), dtype="f16").copy(gpu),
        nk.ShapesPackedMatrix(*concatenated(moved), dtype="f16").copy(gpu),
    )
    out = nk.zeros((1, 1), dtype="f32").copy(capabilities=gpu)
    rotations = nk.zeros((1, 1, 3, 3), dtype="f32").copy(capabilities=gpu)
    KINDS[kind](a, b, out=out, rotations=rotations, capabilities=gpu, **metal_call_arguments(kind, a, gpu))
    nk.stream_synchronize(gpu)
    rotation_found = np.asarray(rotations, dtype=np.float64).reshape(3, 3)
    centered_cloud, centered_moved = (
        points.astype(np.float64) - points.astype(np.float64).mean(0) for points in (cloud, moved)
    )
    assert_allclose(centered_moved @ rotation_found.T, centered_cloud, atol=2e-2)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_metal
def test_metal_stream_joins_and_keeps_borrows(np_rng: np.random.Generator):
    """`nk.stream_synchronize` waits for a stream of its own, whose packs and outputs may die before it does."""
    gpu = nk.capabilities_enabled_metal(0)
    stream = nk.Stream.metal(0)
    _, heap, packs, out = metal_operands(np_rng, "chamfers", stream=stream)
    expected = np.asarray(nk.chamfers_packed(heap, heap, capabilities=nk.Capability.SERIAL))
    np.asarray(out).fill(-1.0)
    nk.chamfers_packed(packs, packs, out=out, capabilities=gpu, stream=stream)
    nk.stream_synchronize(gpu, stream=stream)
    assert_allclose(np.asarray(out), expected, atol=METAL_TOLERANCES["chamfers"])

    # Metal retains what a command uses, so nothing here dangles before the join
    np.asarray(out).fill(-1.0)
    nk.chamfers_packed(packs, packs, out=out, capabilities=gpu, stream=stream)
    del packs
    gc.collect()
    nk.stream_synchronize(gpu, stream=stream)
    assert_allclose(np.asarray(out), expected, atol=METAL_TOLERANCES["chamfers"])


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_metal
def test_metal_refuses_what_it_cannot_reach(np_rng: np.random.Generator):
    """Plain NumPy outputs and heap packs raise before a kernel runs, and every GPU call needs its outputs."""
    gpu, heap, packs, out = metal_operands(np_rng, "chamfers")
    with pytest.raises(BufferError):
        nk.chamfers_packed(packs, packs, out=np.zeros((3, 3), dtype=np.float32), capabilities=gpu)
    with pytest.raises(BufferError):
        KINDS["hausdorffs"](packs, packs, out=out, rotations=np.zeros((3, 3, 3, 3), dtype=np.float32), capabilities=gpu)
    with pytest.raises(ValueError, match="on a GPU needs out="):
        nk.chamfers_packed(packs, packs, capabilities=gpu)
    with pytest.raises(BufferError):
        nk.chamfers_packed(packs, heap, out=out, capabilities=gpu)
    nk.stream_synchronize(gpu)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_shapes_refuse_malformed_inputs(np_rng: np.random.Generator):
    """Malformed clouds, dtypes, operands and rotation buffers raise before any kernel runs."""
    cloud = random_cloud(np_rng, 4)
    with pytest.raises(ValueError, match="matrix"):
        nk.ShapesPackedMatrix(*concatenated(cloud[:, :2]))
    with pytest.raises(ValueError, match="Unsupported shapes dtype"):
        nk.ShapesPackedMatrix(*concatenated(cloud), dtype="i32")
    with pytest.raises(ValueError, match="offsets must be uint32"):
        nk.ShapesPackedMatrix(cloud, np.array([0, -1, 4], dtype=np.int64))
    with pytest.raises(ValueError, match="offsets must end"):
        nk.ShapesPackedMatrix(cloud, np.array([0, 3], dtype=np.uint32))
    with pytest.raises(ValueError, match="unexpected dimensions"):
        nk.ShapesPackedMatrix(cloud, np.array([0, 3, 2, 4], dtype=np.uint32))
    half, single = (
        nk.ShapesPackedMatrix(*concatenated(cloud), dtype="f16"),
        nk.ShapesPackedMatrix(*concatenated(cloud), dtype="f32"),
    )
    with pytest.raises(TypeError):
        nk.chamfers_packed(half, single)
    with pytest.raises(TypeError):
        nk.hausdorffs_packed(single, cloud)
    with pytest.raises(TypeError):
        nk.wassersteinprocrustes_packed(single, single, True)
    with pytest.raises(ValueError, match="rotations must be a writable"):
        nk.chamfers_packed(single, single, rotations=np.zeros((1, 1, 3, 3)))
    with pytest.raises(ValueError, match="rotations must be a writable"):
        nk.chamfers_packed(single, single, rotations=np.zeros((1, 2, 3, 3), dtype=np.float32))
    spaced = np.zeros((1, 1, 3, 6), dtype=np.float32)
    with pytest.raises(ValueError, match="rotations must be a writable"):
        nk.chamfers_packed(single, single, rotations=spaced[..., ::2])
    read_only = np.zeros((1, 1, 3, 3), dtype=np.float32)
    read_only.flags.writeable = False
    with pytest.raises(BufferError):
        nk.chamfers_packed(single, single, rotations=read_only)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
@pytest.mark.parametrize("kind", ["hausdorffs", "chamfers"])
def test_limit_keeps_distances_within_it(capabilities, kind: str, dtype: str, np_rng: np.random.Generator):
    """A pair within `limit` stays exact, and one past it reports a lower bound still past it."""
    a = nk.ShapesPackedMatrix(*concatenated(*[random_cloud(np_rng, size) for size in (9, 33, 64)]), dtype=dtype)
    b = nk.ShapesPackedMatrix(
        *concatenated(*[random_cloud(np_rng, size) * scale for size, scale in ((17, 1.0), (40, 6.0))]), dtype=dtype
    )
    packed = getattr(nk, f"{kind}_packed")
    exact = np.asarray(packed(a, b, capabilities=capabilities))
    tolerance = INPUT_TOLERANCES[dtype]
    for limit in (0.0, float(np.min(exact)), float(np.median(exact)), float(np.max(exact)) * 2):
        bounded = np.asarray(packed(a, b, limit=limit, capabilities=capabilities))
        within = exact <= limit
        assert_allclose(bounded[within], exact[within], atol=tolerance, rtol=0)
        assert np.all(bounded[~within] > limit - tolerance)
        assert np.all(bounded[~within] <= exact[~within] + tolerance)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("kind", ["chamfers", "wassersteinprocrustes", "gromovwassersteins"])
@pytest.mark.parametrize("threads", [1, 3])
def test_workspace_matches_the_allocated_one(capabilities, kind: str, threads: int, np_rng: np.random.Generator):
    """A caller's `workspace` of either queried size scores as the allocated one, and a shorter one raises."""
    a = nk.ShapesPackedMatrix(*concatenated(*[random_cloud(np_rng, size) for size in (9, 21, 14, 7)]), dtype="f32")
    b = nk.ShapesPackedMatrix(*concatenated(*[random_cloud(np_rng, size) for size in (17, 11)]), dtype="f32")
    packed = getattr(nk, f"{kind}_packed")
    record = getattr(nk, f"{kind}_packed_workspace")(a, b, stream=nk.Stream.cpu(threads), capabilities=capabilities)
    assert isinstance(record, nk.Workspace)
    expected = np.asarray(packed(a, b, stream=nk.Stream.cpu(threads), capabilities=capabilities))
    for size in (record.device.smallest_bytes, record.device.fastest_bytes):
        workspace = np.zeros(size, dtype=np.uint8)
        distances = np.asarray(
            packed(a, b, workspace=workspace, stream=nk.Stream.cpu(threads), capabilities=capabilities)
        )
        assert_allclose(distances, expected)
    if record.device.smallest_bytes:
        short = np.zeros(record.device.smallest_bytes - 1, dtype=np.uint8)
        with pytest.raises(ValueError, match="workspace needs at least"):
            packed(a, b, workspace=short, stream=nk.Stream.cpu(threads), capabilities=capabilities)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_cuda_or_rocm
@pytest.mark.parametrize("kind", ["chamfers", "wassersteinprocrustes", "gromovwassersteins"])
def test_gpu_workspace_matches_the_allocated_one(kind: str, np_rng: np.random.Generator):
    """A GPU call scores alike in a caller workspace and its own, and refuses a short one."""
    packs = nk.ShapesPackedMatrix(
        *concatenated(*[random_cloud(np_rng, size) for size in (9, 21, 14)]), dtype="f32"
    ).copy(GPU)
    packed = getattr(nk, f"{kind}_packed")
    record = getattr(nk, f"{kind}_packed_workspace")(packs, packs, capabilities=GPU)
    outs = [nk.zeros((3, 3), dtype="f64").copy(capabilities=GPU) for _ in range(2)]
    workspace = nk.zeros((max(record.device.fastest_bytes, 1),), dtype="u8").copy(capabilities=GPU)
    packed(packs, packs, out=outs[0], workspace=workspace, capabilities=GPU)
    packed(packs, packs, out=outs[1], capabilities=GPU)
    nk.stream_synchronize(GPU)
    assert_allclose(np.asarray(outs[0]), np.asarray(outs[1]), atol=1e-9, rtol=1e-6)
    if record.device.smallest_bytes:
        short = nk.zeros((record.device.smallest_bytes - 1,), dtype="u8").copy(capabilities=GPU)
        with pytest.raises(ValueError, match="workspace needs at least"):
            packed(packs, packs, out=outs[0], workspace=short, capabilities=GPU)
        with pytest.raises(ValueError, match="workspace on a GPU"):
            packed(
                packs, packs, out=outs[0], workspace=np.zeros(record.device.fastest_bytes, np.uint8), capabilities=GPU
            )


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_out_receives_the_distances(capabilities, np_rng: np.random.Generator):
    """`out` is filled and returned, and one of the wrong dtype or shape raises."""
    a = nk.ShapesPackedMatrix(*concatenated(*[random_cloud(np_rng, 12), random_cloud(np_rng, 12)]), dtype="f32")
    b = nk.ShapesPackedMatrix(*concatenated(random_cloud(np_rng, 12)), dtype="f32")
    out = np.zeros((2, 1), dtype=np.float64)
    returned = nk.hausdorffs_packed(a, b, out=out, capabilities=capabilities)
    assert returned is out
    assert_allclose(out, np.asarray(nk.hausdorffs_packed(a, b, capabilities=capabilities)))
    with pytest.raises(ValueError, match="out must be a writable"):
        nk.hausdorffs_packed(a, b, out=np.zeros((2, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="out must be a writable"):
        nk.hausdorffs_packed(a, b, out=np.zeros((1, 2), dtype=np.float64))


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.skipif(not scipy_available, reason="SciPy is not installed")
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16"])
def test_rmsds_match_kabsch(capabilities, dtype: str, np_rng: np.random.Generator):
    """`rmsds_packed` matches the Kabsch RMSD of the point-by-point correspondence."""
    a = random_cloud(np_rng, 32)
    b = (a + np_rng.normal(scale=0.1, size=a.shape)) @ random_rotation(np_rng) + np_rng.normal(size=3)
    distances = nk.rmsds_packed(
        nk.ShapesPackedMatrix(*concatenated(a), dtype=dtype),
        nk.ShapesPackedMatrix(*concatenated(b), dtype=dtype),
        capabilities=capabilities,
    )
    _, root_sum_squares = Rotation.align_vectors(a - a.mean(axis=0), b - b.mean(axis=0))
    expected = root_sum_squares / math.sqrt(len(a))
    assert_allclose(float(distances[0, 0]), expected, atol=INPUT_TOLERANCES[dtype], rtol=0)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_each_kind_takes_only_its_own_keywords(np_rng: np.random.Generator):
    """The same `limit` and `workspace` a kind lacks in C++ and Rust is refused here."""
    packed = nk.ShapesPackedMatrix(*concatenated(random_cloud(np_rng, 8)), dtype="f32")
    with pytest.raises(TypeError):
        nk.hausdorffs_packed(packed, packed, workspace=np.zeros(64, dtype=np.uint8))
    with pytest.raises(TypeError):
        nk.wassersteinprocrustes_packed(packed, packed, limit=1.0)
    with pytest.raises(TypeError):
        nk.rmsds_packed(packed, packed, limit=1.0)
    with pytest.raises(TypeError):
        nk.rmsds_packed(packed, packed, rotations=np.zeros((1, 1, 3, 3), dtype=np.float32))
