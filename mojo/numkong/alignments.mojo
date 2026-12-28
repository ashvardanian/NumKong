"""Alignment, warping and superposition of two ordered chains of points.

File: mojo/numkong/alignments.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int

from numkong.devices import Stream
from numkong.library import KernelName
from numkong.types import (
    Capabilities,
    Error,
    Input,
    MatrixView,
    Output,
    ScalarKind,
    Size,
    StreamHandle,
    Workspace,
    _check,
    _input,
    _optional_input,
    _output,
    _output_slot,
    _require,
    _slot,
)

# region Signatures

comptime AlignmentWorkspaceKernel = def(
    Size, Size, Pointer[Workspace, MutAnyOrigin], Capabilities, StreamHandle
) thin abi("C") -> c_int
"""The rows, the columns, and the scratch they take."""

comptime AlignmentKernel = def(
    Input,
    Size,
    Size,
    Size,
    Optional[Input],
    Optional[Input],
    Float64,
    Float64,
    Output,
    Output,
    Size,
    Pointer[Size, MutAnyOrigin],
    Pointer[Float64, MutAnyOrigin],
    Output,
    Size,
    Capabilities,
    StreamHandle,
) thin abi("C") -> c_int
"""The similarities, their rows, columns and stride, the bands, the gap costs, the path with its room and count, the
score, and the scratch."""

comptime WarpingKernel = def(
    Input,
    Size,
    Size,
    Size,
    Optional[Input],
    Optional[Input],
    Output,
    Output,
    Size,
    Pointer[Size, MutAnyOrigin],
    Pointer[Float64, MutAnyOrigin],
    Output,
    Size,
    Capabilities,
    StreamHandle,
) thin abi("C") -> c_int
"""The costs, their rows, columns and stride, the bands, the path with its room and count, the cost, and the scratch."""

comptime SuperpositionKernel = def(
    Input,
    Size,
    Input,
    Size,
    Input,
    Input,
    Size,
    Output,
    Output,
    Pointer[Float64, MutAnyOrigin],
    Capabilities,
    StreamHandle,
) thin abi("C") -> c_int
"""Both chains and their counts, the pairs and their count, the rotation, the translation, and the distance."""

# endregion Signatures

comptime ALIGNMENT_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_alignment_workspace_f64_best"),
    KernelName(ScalarKind.F32, "nk_alignment_workspace_f32_best"),
]
"""`nk_alignment_workspace_*_best`."""

comptime ALIGNMENT_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_alignment_f64_best"),
    KernelName(ScalarKind.F32, "nk_alignment_f32_best"),
]
"""`nk_alignment_*_best`."""

comptime WARPING_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_warping_workspace_f64_best"),
    KernelName(ScalarKind.F32, "nk_warping_workspace_f32_best"),
]
"""`nk_warping_workspace_*_best`."""

comptime WARPING_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_warping_f64_best"),
    KernelName(ScalarKind.F32, "nk_warping_f32_best"),
]
"""`nk_warping_*_best`."""

comptime SUPERPOSITION_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.F64, "nk_superposition_f64_best"),
    KernelName(ScalarKind.F32, "nk_superposition_f32_best"),
]
"""`nk_superposition_*_best`."""


def alignment_workspace[kind: ScalarKind](rows: Int, columns: Int, stream: Stream[_]) raises Error -> Workspace:
    """Sizes the scratch of `alignment`. Calls `nk_alignment_workspace_*_best`.

    Parameters:
        kind: `F64` or `F32`.

    Args:
        rows: The rows of the matrix.
        columns: Its columns.
        stream: Where the call will compute.

    Returns:
        The bytes the call takes.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .alignment_workspace.kernel[kind]()(rows, columns, _slot(workspace), stream.capabilities(), stream.handle()),
        "nk_alignment_workspace",
    )
    return workspace


def alignment[
    kind: ScalarKind,
    band_begins_origin: ImmOrigin,
    band_ends_origin: ImmOrigin,
    path_rows_origin: MutOrigin,
    path_columns_origin: MutOrigin,
    workspace_origin: MutOrigin,
    //,
](
    similarities: MatrixView[kind, _],
    band_begins: Span[UInt32, band_begins_origin],
    band_ends: Span[UInt32, band_ends_origin],
    gap_open: Float64,
    gap_extend: Float64,
    path_rows: Span[UInt32, path_rows_origin],
    path_columns: Span[UInt32, path_columns_origin],
    mut path_count: Int,
    mut result: Float64,
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[_],
) raises Error:
    """Finds the best alignment of two chains with affine gaps, free at both ends.

    Calls `nk_alignment_*_best`.

    Parameters:
        kind: `F64` or `F32`, inferred.
        band_begins_origin: Where the band's first columns live, inferred.
        band_ends_origin: Where the band's ends live, inferred.
        path_rows_origin: Where the rows of the path land, inferred.
        path_columns_origin: Where the columns of the path land, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        similarities: One row per element of the first chain, and one column per element of the second.
        band_begins: The first column each row visits, or none for the whole row.
        band_ends: The column after the last each row visits, or none.
        gap_open: The cost of the first step of a gap.
        gap_extend: The cost of each further step.
        path_rows: The row of every matched pair, with room for the rows and columns together.
        path_columns: The column of each, with as much room.
        path_count: The length of the path, in memory the device reaches.
        result: The score of the alignment, in memory the device reaches.
        workspace: Scratch as `alignment_workspace` sizes it.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the bands are not one per row.
    """
    _require(
        len(band_begins) == len(band_ends) and (len(band_begins) == 0 or len(band_begins) == similarities.rows),
        "nk_alignment",
    )
    _check(
        stream.library()
        .symbols()
        .alignment.kernel[kind]()(
            similarities._address(),
            similarities.rows,
            similarities.columns,
            similarities.stride_bytes,
            _optional_input(band_begins),
            _optional_input(band_ends),
            gap_open,
            gap_extend,
            _output(path_rows),
            _output(path_columns),
            min(len(path_rows), len(path_columns)),
            _slot(path_count),
            _slot(result),
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_alignment",
    )


def warping_workspace[kind: ScalarKind](rows: Int, columns: Int, stream: Stream[_]) raises Error -> Workspace:
    """Sizes the scratch of `warping`. Calls `nk_warping_workspace_*_best`.

    Parameters:
        kind: `F64` or `F32`.

    Args:
        rows: The rows of the matrix.
        columns: Its columns.
        stream: Where the call will compute.

    Returns:
        The bytes the call takes.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .warping_workspace.kernel[kind]()(rows, columns, _slot(workspace), stream.capabilities(), stream.handle()),
        "nk_warping_workspace",
    )
    return workspace


def warping[
    kind: ScalarKind,
    band_begins_origin: ImmOrigin,
    band_ends_origin: ImmOrigin,
    path_rows_origin: MutOrigin,
    path_columns_origin: MutOrigin,
    workspace_origin: MutOrigin,
    //,
](
    costs: MatrixView[kind, _],
    band_begins: Span[UInt32, band_begins_origin],
    band_ends: Span[UInt32, band_ends_origin],
    path_rows: Span[UInt32, path_rows_origin],
    path_columns: Span[UInt32, path_columns_origin],
    mut path_count: Int,
    mut result: Float64,
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[_],
) raises Error:
    """Finds the cheapest warping of one chain onto another, from their first elements to their last.

    Calls `nk_warping_*_best`.

    Parameters:
        kind: `F64` or `F32`, inferred.
        band_begins_origin: Where the band's first columns live, inferred.
        band_ends_origin: Where the band's ends live, inferred.
        path_rows_origin: Where the rows of the path land, inferred.
        path_columns_origin: Where the columns of the path land, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        costs: One row per element of the first chain, and one column per element of the second.
        band_begins: The first column each row visits, or none for the whole row.
        band_ends: The column after the last each row visits, or none.
        path_rows: The row of every cell of the path, with room for the rows and columns together.
        path_columns: The column of each, with as much room.
        path_count: The length of the path, in memory the device reaches.
        result: The cost of the path, infinite when the bands cut it, in memory the device reaches.
        workspace: Scratch as `warping_workspace` sizes it.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the bands are not one per row.
    """
    _require(
        len(band_begins) == len(band_ends) and (len(band_begins) == 0 or len(band_begins) == costs.rows),
        "nk_warping",
    )
    _check(
        stream.library()
        .symbols()
        .warping.kernel[kind]()(
            costs._address(),
            costs.rows,
            costs.columns,
            costs.stride_bytes,
            _optional_input(band_begins),
            _optional_input(band_ends),
            _output(path_rows),
            _output(path_columns),
            min(len(path_rows), len(path_columns)),
            _slot(path_count),
            _slot(result),
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_warping",
    )


def superposition[
    dtype: DType,
    a_origin: ImmOrigin,
    b_origin: ImmOrigin,
    pairs_a_origin: ImmOrigin,
    pairs_b_origin: ImmOrigin,
    rotation_origin: MutOrigin,
    translation_origin: MutOrigin,
    //,
](
    a_points: Span[Scalar[dtype], a_origin],
    b_points: Span[Scalar[dtype], b_origin],
    pairs_a: Span[UInt32, pairs_a_origin],
    pairs_b: Span[UInt32, pairs_b_origin],
    rotation: Span[Float64, rotation_origin],
    translation: Span[Float64, translation_origin],
    mut rmsd: Float64,
    stream: Stream[_],
) raises Error:
    """Fits the rotation and translation that take paired points of one chain onto the other: b ≈ R × a + t.

    Calls `nk_superposition_*_best`.

    Parameters:
        dtype: `Float64` or `Float32`, inferred.
        a_origin: Where the moving points live, inferred.
        b_origin: Where the target points live, inferred.
        pairs_a_origin: Where the moving side of the pairs lives, inferred.
        pairs_b_origin: Where the target side of the pairs lives, inferred.

    Args:
        a_points: The moving points, three interleaved coordinates each.
        b_points: The target points, three interleaved coordinates each.
        pairs_a: The moving point of every pair.
        pairs_b: The target point of every pair.
        rotation: The row-major rotation, in memory the device reaches.
        translation: The translation, in memory the device reaches.
        rmsd: The root mean square distance of the fitted pairs, in memory the device reaches.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when a chain is not whole points or the pairs differ in length.
    """
    comptime kind = ScalarKind.of[dtype]()
    _require(len(a_points) % 3 == 0 and len(b_points) % 3 == 0 and len(pairs_a) == len(pairs_b), "nk_superposition")
    _require(len(rotation) == 9 and len(translation) == 3, "nk_superposition")
    _check(
        stream.library()
        .symbols()
        .superposition.kernel[kind]()(
            _input(a_points),
            len(a_points) // 3,
            _input(b_points),
            len(b_points) // 3,
            _input(pairs_a),
            _input(pairs_b),
            len(pairs_a),
            _output(rotation),
            _output(translation),
            _slot(rmsd),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_superposition",
    )
