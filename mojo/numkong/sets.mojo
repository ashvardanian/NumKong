"""Distances between every set of one matrix and every set of another, packed once by `dots_pack`.

File: mojo/numkong/sets.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from numkong.devices import Allocator, Stream, _require_packed
from numkong.dots import (
    DotsPackedMatrix,
    PackedKernel,
    PackedWorkspaceKernel,
    SymmetricKernel,
    SymmetricWorkspaceKernel,
)
from numkong.library import KernelName
from numkong.types import (
    Error,
    MatrixSpan,
    MatrixView,
    ScalarKind,
    Workspace,
    _check,
    _input,
    _output,
    _require,
    _slot,
)

comptime HAMMINGS_PACKED_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.U1X8, "nk_hammings_packed_workspace_u1_best"),
]
"""`nk_hammings_packed_workspace_*_best`."""

comptime HAMMINGS_PACKED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.U1X8, "nk_hammings_packed_u1_best"),
]
"""`nk_hammings_packed_*_best`."""

comptime HAMMINGS_SYMMETRIC_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.U1X8, "nk_hammings_symmetric_workspace_u1_best"),
]
"""`nk_hammings_symmetric_workspace_*_best`."""

comptime HAMMINGS_SYMMETRIC_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.U1X8, "nk_hammings_symmetric_u1_best"),
]
"""`nk_hammings_symmetric_*_best`."""

comptime JACCARDS_PACKED_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.U1X8, "nk_jaccards_packed_workspace_u1_best"),
]
"""`nk_jaccards_packed_workspace_*_best`."""

comptime JACCARDS_PACKED_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.U1X8, "nk_jaccards_packed_u1_best"),
]
"""`nk_jaccards_packed_*_best`."""

comptime JACCARDS_SYMMETRIC_WORKSPACE_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.U1X8, "nk_jaccards_symmetric_workspace_u1_best"),
]
"""`nk_jaccards_symmetric_workspace_*_best`."""

comptime JACCARDS_SYMMETRIC_KERNELS: List[KernelName] = [
    KernelName(ScalarKind.U1X8, "nk_jaccards_symmetric_u1_best"),
]
"""`nk_jaccards_symmetric_*_best`."""


def hammings_packed_workspace[
    kind: ScalarKind
](rows: Int, columns: Int, depth: Int, stream: Stream[_]) raises Error -> Workspace:
    """Sizes the scratch of `hammings_packed`. Calls `nk_hammings_packed_workspace_*_best`.

    Parameters:
        kind: The kind of the inputs.

    Args:
        rows: The rows to multiply.
        columns: The packed rows.
        depth: The dimensions of each.
        stream: Where the call will compute.

    Returns:
        The bytes the call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .hammings_packed_workspace.kernel[kind]()(
            rows, columns, depth, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_hammings_packed_workspace",
    )
    return workspace


def hammings_packed[
    stored: ScalarKind, kind: ScalarKind, A: Allocator, result_kind: ScalarKind, workspace_origin: MutOrigin, //
](
    a: MatrixView[stored, _],
    packed: DotsPackedMatrix[kind, A],
    results: MatrixSpan[result_kind, _],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[A.vendor],
) raises Error:
    """Counts the bits that differ between every row and every packed row. Calls `nk_hammings_packed_*_best`.

    Parameters:
        stored: The kind of the rows, inferred.
        kind: The kind of the inputs, inferred.
        A: Where the pack lives, inferred.
        result_kind: The kind of the results, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        a: The rows, of the pack's depth.
        packed: The columns, packed by `dots_pack`.
        results: One row per row of `a`, and one column per packed row.
        workspace: Scratch as `hammings_packed_workspace` sizes it, aligned as every allocator here aligns.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert stored == kind, "the rows and the pack hold different kinds"
    comptime assert result_kind == ScalarKind.of[DType.uint32](), "the results are of another kind"
    _require_packed(packed._storage, stream, "nk_hammings_packed")
    _require(a.rows == results.rows, "nk_hammings_packed")
    _check(
        stream.library()
        .symbols()
        .hammings_packed.kernel[kind]()(
            a._address(),
            _input(packed._storage.device_span()),
            results._output(),
            a.rows,
            results.columns,
            a.columns,
            a.stride_bytes,
            results.stride_bytes,
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_hammings_packed",
    )


def hammings_symmetric_workspace[
    kind: ScalarKind
](count: Int, depth: Int, stream: Stream[_], *, rows_begin: Int = 0, rows_end: Int = Int.max) raises Error -> Workspace:
    """Sizes the scratch of `hammings_symmetric`. Calls `nk_hammings_symmetric_workspace_*_best`.

    Parameters:
        kind: The kind of the inputs.

    Args:
        count: The number of vectors.
        depth: The dimensions of each.
        stream: Where the call will compute.
        rows_begin: The first row to write.
        rows_end: The row after the last, clamped to the rows there are.

    Returns:
        The bytes the call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .hammings_symmetric_workspace.kernel[kind]()(
            count, depth, rows_begin, rows_end, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_hammings_symmetric_workspace",
    )
    return workspace


def hammings_symmetric[
    kind: ScalarKind, result_kind: ScalarKind, workspace_origin: MutOrigin, //
](
    vectors: MatrixView[kind, _],
    results: MatrixSpan[result_kind, _],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[_],
    *,
    rows_begin: Int = 0,
    rows_end: Int = Int.max,
) raises Error:
    """Counts the bits that differ between every two sets.

    Writes the diagonal and what is right of it in some rows. Calls `nk_hammings_symmetric_*_best`.

    Parameters:
        kind: The kind of the vectors, inferred.
        result_kind: The kind of the results, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        vectors: The vectors.
        results: A square matrix over them, whole even when only some rows are written.
        workspace: Scratch as `hammings_symmetric_workspace` sizes it, aligned as every allocator here aligns.
        stream: Where to compute.
        rows_begin: The first row to write.
        rows_end: The row after the last, clamped to the rows there are.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
    """
    comptime assert result_kind == ScalarKind.of[DType.uint32](), "the results are of another kind"
    _require(results.rows == vectors.rows and results.columns == vectors.rows, "nk_hammings_symmetric")
    _check(
        stream.library()
        .symbols()
        .hammings_symmetric.kernel[kind]()(
            vectors._address(),
            vectors.rows,
            vectors.columns,
            vectors.stride_bytes,
            results._output(),
            results.stride_bytes,
            rows_begin,
            rows_end,
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_hammings_symmetric",
    )


def jaccards_packed_workspace[
    kind: ScalarKind
](rows: Int, columns: Int, depth: Int, stream: Stream[_]) raises Error -> Workspace:
    """Sizes the scratch of `jaccards_packed`. Calls `nk_jaccards_packed_workspace_*_best`.

    Parameters:
        kind: The kind of the inputs.

    Args:
        rows: The rows to multiply.
        columns: The packed rows.
        depth: The dimensions of each.
        stream: Where the call will compute.

    Returns:
        The bytes the call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .jaccards_packed_workspace.kernel[kind]()(
            rows, columns, depth, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_jaccards_packed_workspace",
    )
    return workspace


def jaccards_packed[
    stored: ScalarKind, kind: ScalarKind, A: Allocator, result_kind: ScalarKind, workspace_origin: MutOrigin, //
](
    a: MatrixView[stored, _],
    packed: DotsPackedMatrix[kind, A],
    results: MatrixSpan[result_kind, _],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[A.vendor],
) raises Error:
    """Measures one minus the share every row and every packed row have in common. Calls `nk_jaccards_packed_*_best`.

    Parameters:
        stored: The kind of the rows, inferred.
        kind: The kind of the inputs, inferred.
        A: Where the pack lives, inferred.
        result_kind: The kind of the results, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        a: The rows, of the pack's depth.
        packed: The columns, packed by `dots_pack`.
        results: One row per row of `a`, and one column per packed row.
        workspace: Scratch as `jaccards_packed_workspace` sizes it, aligned as every allocator here aligns.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
        `MISSING_KERNEL` for a pack made for other capabilities.
    """
    comptime assert stored == kind, "the rows and the pack hold different kinds"
    comptime assert result_kind == ScalarKind.of[DType.float32](), "the results are of another kind"
    _require_packed(packed._storage, stream, "nk_jaccards_packed")
    _require(a.rows == results.rows, "nk_jaccards_packed")
    _check(
        stream.library()
        .symbols()
        .jaccards_packed.kernel[kind]()(
            a._address(),
            _input(packed._storage.device_span()),
            results._output(),
            a.rows,
            results.columns,
            a.columns,
            a.stride_bytes,
            results.stride_bytes,
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_jaccards_packed",
    )


def jaccards_symmetric_workspace[
    kind: ScalarKind
](count: Int, depth: Int, stream: Stream[_], *, rows_begin: Int = 0, rows_end: Int = Int.max) raises Error -> Workspace:
    """Sizes the scratch of `jaccards_symmetric`. Calls `nk_jaccards_symmetric_workspace_*_best`.

    Parameters:
        kind: The kind of the inputs.

    Args:
        count: The number of vectors.
        depth: The dimensions of each.
        stream: Where the call will compute.
        rows_begin: The first row to write.
        rows_end: The row after the last, clamped to the rows there are.

    Returns:
        The bytes the call takes; all zero when it takes none.
    """
    var workspace = Workspace()
    _check(
        stream.library()
        .symbols()
        .jaccards_symmetric_workspace.kernel[kind]()(
            count, depth, rows_begin, rows_end, _slot(workspace), stream.capabilities(), stream.handle()
        ),
        "nk_jaccards_symmetric_workspace",
    )
    return workspace


def jaccards_symmetric[
    kind: ScalarKind, result_kind: ScalarKind, workspace_origin: MutOrigin, //
](
    vectors: MatrixView[kind, _],
    results: MatrixSpan[result_kind, _],
    workspace: Span[UInt8, workspace_origin],
    stream: Stream[_],
    *,
    rows_begin: Int = 0,
    rows_end: Int = Int.max,
) raises Error:
    """Measures one minus the share every two sets have in common.

    Writes the diagonal and what is right of it in some rows. Calls `nk_jaccards_symmetric_*_best`.

    Parameters:
        kind: The kind of the vectors, inferred.
        result_kind: The kind of the results, inferred.
        workspace_origin: Where the scratch lives, inferred.

    Args:
        vectors: The vectors.
        results: A square matrix over them, whole even when only some rows are written.
        workspace: Scratch as `jaccards_symmetric_workspace` sizes it, aligned as every allocator here aligns.
        stream: Where to compute.
        rows_begin: The first row to write.
        rows_end: The row after the last, clamped to the rows there are.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the shapes disagree.
    """
    comptime assert result_kind == ScalarKind.of[DType.float32](), "the results are of another kind"
    _require(results.rows == vectors.rows and results.columns == vectors.rows, "nk_jaccards_symmetric")
    _check(
        stream.library()
        .symbols()
        .jaccards_symmetric.kernel[kind]()(
            vectors._address(),
            vectors.rows,
            vectors.columns,
            vectors.stride_bytes,
            results._output(),
            results.stride_bytes,
            rows_begin,
            rows_end,
            _output(workspace),
            len(workspace),
            stream.capabilities(),
            stream.handle(),
        ),
        "nk_jaccards_symmetric",
    )
